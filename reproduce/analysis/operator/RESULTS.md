# OPERATOR: results (POST HOC, 2026-11-30)

Everything in this file is post hoc: computed on 2026-11-30 from runs scored long before, under no criterion fixed for it.
Plan: `PLAN_OPERATOR.md` (written before any value here was computed; one departure was found when the code first ran,
D6 below). Work tree `icml-cut8`, branch `icml/cut8`, head `0d42f6c4`; nothing outside this folder was written, no paper
file was edited, nothing was committed, no cluster was contacted.

Second pass (2026-11-30, after the check of this analysis): the check's findings are applied here. Changed: the criteria
tally (two rows added, C111 and C112; Sec. 2 T5), the closed-population reading (Sec. 3), the seed-level wording (Sec. 4),
the sentences for the paper (Sec. 6, now the ones the paper prints), the keys (`make_keys.py` rewritten: table keys, closed-
population keys, rounding of bounds) and two notes below. `operator_metrics.py` and `seed_level.py` were not changed or
rerun: no finding changes a number they produce. The paper's keys are read by `v4/plan/make_claims.py` from
`out/keys_proposed.tsv`.

Notes added in the second pass:
- Run selection. `find_runs` in `operator_metrics.py` json-loads every `meta.json` under each pulled folder before it
  filters by engine label. It therefore parsed the `meta.json` (metadata only) of 8 runs that are not scored: the 6
  exploratory vllm-fcfs `agentload_e2_burst` runs in `e2_native_vllm_burst_pulled_20261026-101256` and the 2 sglang-lpm-r1
  closed runs in `stageC_1706210x`. No requests, sessions or plan file of those runs was opened, and nothing of them enters
  any output. Likewise, in `r7_native_grid_vllm` only the `meta.json` of the exploratory e2 runs was parsed.
- BASE hashes. `PLAN_BASE.md` hashed f6090184... when `operator_metrics.py` ran (16:56) and e701895e2aeb5216... after it was
  modified at 16:59; `base_measure.py` hashes 8e61adbb... in both. The check compared Sec. 5 as it stands at e701895e with the
  code: W1/W0, M1, M2 with B = 2 x the pooled no-burst p95, M3, M4 and the engine-histogram window match, apart from D1 to D6
  and per-hour units. `out/manifest.json` keeps the first hash (it is the hash at run time).

## 0. Files and how to rerun

| file | what |
|---|---|
| `scripts/operator_metrics.py` | reads the 99 scored runs and the 41 closed-population runs; writes `out/per_run.csv`, `summary.csv`, `pairs.csv`, `pairs_summary.csv`, `latency_target_B.csv`, `pairing.csv`, `closed_loop.csv`, `closed_loop_summary.csv`, `manifest.json` |
| `scripts/count_criteria.py` | reads only `paper/sections/appG.tex`; writes `out/criteria_count.csv` (110 lines, one per item, with appG line numbers) and `out/criteria_totals.txt` |
| `scripts/seed_level.py` | reads `out/per_run.csv`; writes `out/seed_level.txt` |
| `scripts/make_keys.py` | reads `out/*.csv`; writes `out/keys_proposed.tsv` (every proposed key with its value and source) and `out/tables.md` (the tables below) |

From the work tree root, in this order: `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="src;." <venv python>
paper_icml/v4/analysis_2026-11-30/operator/scripts/operator_metrics.py`, then `count_criteria.py`, `seed_level.py`,
`make_keys.py`. Run time about 40 s.

Runs (manifest): standard 18, own pool 18, vLLM 18, Llama-3.1-8B 18, H200 600k 18 (each = 2 rates x 3 seeds x 3 variants,
all `finished`, 8,700 s), rescue 9; 0 pairing failures (the Poisson sessions' plan, arrival times, turn counts and tool
totals, is identical in every variant of a configuration, rate and seed); 0 refused sessions; 0 completed sessions without a
planned tool time; every run reports cached tokens. Closed-population runs: 41 (7 + 7 + 9 + 9 + 9); the recomputed mu(n) and
follow-up hit fraction equal the registered `prereg/inputs/*/mu_curve.json` values exactly at every n.

## 1. Definitions used, and where they depart from BASE

BASE = `Nova-Research-wt/base-reg/paper_icml/base_2026-11-30/PLAN_BASE.md` Sec. 5 and `score/base_measure.py` (both
uncommitted on 2026-11-30; sha256 f6090184... and 8e61adbb..., recorded in `out/manifest.json`). Copied, not imported.

- Windows by session arrival, as BASE: W1 = [1,200, 6,000) s (after the burst), W0 = [0, 6,000) s (the run). Same burst
  protocol as BASE (200 sessions at [1,200, 1,260) s, 8,700 s runs), so the windows carry over unchanged.
- M1 completed sessions per hour of window; M2 goodput = sessions of the window completed with service time
  t_end - arrival - planned tool time <= B, per hour (BASE prints per second). B per configuration and rate = 2 x the p95 of
  the no-burst runs' completed W1 service times pooled over their 3 runs (BASE's rule): 60 to 206 s (`latency_target_B.csv`).
- M3 session first-response latency = first ok completion of the session's turn 1 minus its arrival (gate wait included);
  censored as +inf if none (no session was censored in W1 in any run). Per-turn latency = latency_s + sched_delay_s + pause_s.
- M4 share of sessions that waited at the gate, gate-wait p50 and p95.

Departures (each also in the plan):
- D1 no refused sessions exist in these runs (no shedding), so BASE's refused share is 0 everywhere.
- D2 the burst-test runs have no pause column; pause = 0 there (the rescue runs have it and it is used).
- D3 BASE's M5 end class (trap_v2) is not recomputed; the variant and the test record's outcome stand in its place, with an
  end-state check: follow-up hit fraction over [5,700, 8,700) s. It agrees with the record in all 99 runs: every burst run
  0.000 exactly; no-burst 0.989 to 1.000; capped 0.997 to 1.000; rescue 0.992 to 1.000.
- D4 beside BASE's M1 and M2 over all sessions of the window (which count the 200 burst sessions in the burst, capped and
  rescue variants), M1 and M2 over the Poisson sessions only ("Poisson only"), which are the same sessions in every variant.
- D5 output tokens/s (not in BASE): completion tokens of ok requests completing in [1,200, 8,700) s ("after") or
  [0, 8,700) s, per second; beside it uncached prompt tokens/s. By completion time, not arrival.
- D6 (this text SUPERSEDES the plan's D6, which says the engine TTFT/ITL is read "from the first scrape >= 1,200 s to the
  last <= 8,700 s, as BASE"; the plan is left as written, before the outcomes; found when the code first ran) BASE reads the engine's TTFT and ITL histograms from the
  per-scrape metrics file between 1,200 and 8,700 s. These runs' `metrics.csv` carries no histogram series; the histograms
  exist only in the start and end snapshots `metrics_first.txt` and `metrics_last.txt`. The engine TTFT/ITL here is therefore
  over the WHOLE RUN (end minus start counts), the first 1,200 s included, as the upper bound of the bucket the quantile falls
  in. Reported only.

## 2. Tables

### T1. Per configuration, rate and variant (median over the 3 seeds; per-run values and min/max in `out/summary.csv`)

| configuration | rate | variant | B (s) | completed/h W1 | goodput/h W1 (all) | goodput/h W1 (Poisson only) | first response p50 / p95 / p99 (s) | per-turn p95 (s) | waited | output tok/s after | uncached prompt tok/s after | end hit | engine TTFT p50 / p99 bucket bound (s), whole run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 300k (SGLang, A100) | 1.35 | noburst | 119 | 368 | 368 | 368 | 1.39 / 1.76 / 1.97 | 1.73 | 0% | 148 | 972 | 0.999-1.000 | 0.10 / 0.40 |
| 300k (SGLang, A100) | 1.35 | burst | 119 | 463 | 38.2 | 12.0 | 108 / 157 / 165 | 174 | 0% | 142 | 11,646 | 0.000-0.000 | 200 / 200 |
| 300k (SGLang, A100) | 1.35 | capped | 119 | 518 | 280 | 254 | 38.2 / 756 / 843 | 2.19 | 53% | 187 | 1,390 | 0.999-1.000 | 0.10 / 2.00 |
| 300k (SGLang, A100) | 1.35 | rescue | 119 | 518 | 191 | 164 | 27.9 / 984 / 1,133 | 72.9 | 35% | 187 | 3,252 | 0.999-1.000 | 0.10 / 80.0 |
| 300k (SGLang, A100) | 1.65 | noburst | 132 | 445 | 445 | 445 | 1.46 / 1.88 / 2.18 | 1.86 | 0% | 179 | 1,214 | 0.989-1.000 | 0.10 / 0.40 |
| 300k (SGLang, A100) | 1.65 | burst | 132 | 508 | 42.8 | 18.0 | 126 / 192 / 199 | 228 | 0% | 151 | 11,692 | 0.000-0.000 | 200 / 400 |
| 300k (SGLang, A100) | 1.65 | capped | 132 | 595 | 288 | 263 | 149 / 817 / 857 | 2.18 | 58% | 217 | 1,641 | 0.997-1.000 | 0.10 / 0.80 |
| 300k (SGLang, A100) | 1.65 | rescue | 132 | 595 | 225 | 200 | 35.4 / 857 / 1,020 | 72.2 | 38% | 217 | 3,180 | 0.992-1.000 | 0.10 / 80.0 |
| own pool 955,757 | 2.5 | noburst | 154 | 664 | 664 | 664 | 1.70 / 2.30 / 2.62 | 2.22 | 0% | 277 | 1,800 | 1.000-1.000 | 0.10 / 0.40 |
| own pool 955,757 | 2.5 | burst | 154 | 604 | 76.5 | 24.0 | 153 / 276 / 283 | 367 | 0% | 181 | 12,011 | 0.000-0.000 | 200 / 400 |
| own pool 955,757 | 2.5 | capped | 154 | 814 | 688 | 617 | 1.92 / 218 / 279 | 4.99 | 22% | 318 | 2,064 | 1.000-1.000 | 0.10 / 0.40 |
| own pool 955,757 | 4.0 | noburst | 206 | 1,063 | 1,063 | 1,063 | 2.28 / 3.24 / 3.74 | 3.17 | 0% | 432 | 2,812 | 1.000-1.000 | 0.10 / 0.40 |
| own pool 955,757 | 4.0 | burst | 206 | 722 | 72.0 | 34.5 | 229 / 427 / 446 | 572 | 0% | 214 | 12,405 | 0.000-0.000 | 200 / inf |
| own pool 955,757 | 4.0 | capped | 206 | 1,213 | 1,028 | 950 | 2.61 / 283 / 331 | 5.08 | 27% | 470 | 3,064 | 1.000-1.000 | 0.20 / 0.40 |
| own pool 955,757 | 4.0 | rescue | 206 | 1,213 | 218 | 182 | 312 / 1,201 / 1,293 | 111 | 66% | 470 | 5,596 | 1.000-1.000 | 0.20 / 80.0 |
| vLLM, 300k | 1.35 | noburst | 121 | 334 | 334 | 334 | 1.41 / 1.82 / 2.06 | 1.79 | 0% | 135 | 893 | 1.000-1.000 | 0.10 / 0.25 |
| vLLM, 300k | 1.35 | burst | 121 | 436 | 32.2 | 10.5 | 111 / 172 / 176 | 192 | 0% | 130 | 10,620 | 0.000-0.000 | 160 / 640 |
| vLLM, 300k | 1.35 | capped | 121 | 484 | 265 | 242 | 29.9 / 795 / 884 | 2.51 | 52% | 174 | 1,217 | 1.000-1.000 | 0.10 / 0.50 |
| vLLM, 300k | 1.65 | noburst | 131 | 407 | 407 | 407 | 1.47 / 2.09 / 2.41 | 2.00 | 0% | 165 | 1,091 | 1.000-1.000 | 0.10 / 0.25 |
| vLLM, 300k | 1.65 | burst | 131 | 464 | 34.5 | 12.0 | 137 / 208 / 214 | 260 | 0% | 138 | 10,594 | 0.000-0.000 | 160 / 640 |
| vLLM, 300k | 1.65 | capped | 131 | 557 | 254 | 225 | 165 / 818 / 881 | 2.60 | 60% | 204 | 1,574 | 1.000-1.000 | 0.10 / 2.50 |
| Llama-3.1-8B, 300k | 1.35 | noburst | 147 | 304 | 304 | 304 | 1.58 / 2.32 / 2.65 | 2.22 | 0% | 123 | 802 | 1.000-1.000 | 0.10 / 0.40 |
| Llama-3.1-8B, 300k | 1.35 | burst | 147 | 404 | 38.2 | 15.0 | 118 / 180 / 185 | 197 | 0% | 121 | 9,921 | 0.000-0.000 | 200 / 200 |
| Llama-3.1-8B, 300k | 1.35 | capped | 147 | 454 | 244 | 220 | 48.1 / 866 / 958 | 3.03 | 54% | 163 | 1,077 | 1.000-1.000 | 0.10 / 0.40 |
| Llama-3.1-8B, 300k | 1.65 | noburst | 159 | 374 | 374 | 374 | 1.67 / 2.40 / 2.72 | 2.41 | 0% | 150 | 980 | 1.000-1.000 | 0.10 / 0.40 |
| Llama-3.1-8B, 300k | 1.65 | burst | 159 | 435 | 42.8 | 17.2 | 132 / 220 / 226 | 243 | 0% | 131 | 10,022 | 0.000-0.000 | 200 / 400 |
| Llama-3.1-8B, 300k | 1.65 | capped | 159 | 524 | 244 | 218 | 149 / 859 / 929 | 3.22 | 63% | 189 | 1,423 | 1.000-1.000 | 0.10 / 2.00 |
| H200, 600k | 1.5 | noburst | 60 | 1,078 | 1,078 | 1,078 | 0.66 / 0.80 / 0.88 | 0.79 | 0% | 436 | 2,842 | 1.000-1.000 | 0.10 / 0.10 |
| H200, 600k | 1.5 | burst | 60 | 1,144 | 69.0 | 32.2 | 66.4 / 105 / 110 | 143 | 0% | 375 | 32,657 | 0.000-0.000 | 80.0 / 200 |
| H200, 600k | 1.5 | capped | 60 | 1,228 | 1,004 | 956 | 0.69 / 215 / 269 | 1.09 | 23% | 475 | 3,356 | 1.000-1.000 | 0.10 / 0.40 |
| H200, 600k | 2.0 | noburst | 65 | 1,426 | 1,426 | 1,426 | 0.70 / 0.89 / 1.03 | 0.88 | 0% | 584 | 3,882 | 0.998-1.000 | 0.10 / 0.10 |
| H200, 600k | 2.0 | burst | 65 | 1,336 | 57.0 | 28.5 | 96.9 / 173 / 184 | 226 | 0% | 422 | 33,246 | 0.000-0.000 | 200 / 400 |
| H200, 600k | 2.0 | capped | 65 | 1,576 | 1,210 | 1,178 | 0.77 / 241 / 292 | 1.29 | 28% | 623 | 4,599 | 0.997-1.000 | 0.10 / 0.40 |

Reading: "completed/h W1 (all)" is higher in the burst variant than without the burst at most points only because it counts
the 200 burst sessions; over the Poisson sessions alone the burst variant completed fewer in every pair (T2, M1_W1_base).
The engine's TTFT buckets are coarse (SGLang: ..., 60, 80, 100, 200, 400, +Inf s; vLLM: ..., 80, 160, 640, ...), so a p50 of
"200" means between 100 and 200 s.

### T2. What the trap costs: same-plan pairs, ratio variant / no burst (the pair is the unit; 30 pairs on 3 seed values, 0, 1, 2)

| pair | metric | pairs | seed values | median | min | max | pairs below 1 | per-seed medians |
|---|---|---|---|---|---|---|---|---|
| burst/noburst | goodput W1, all sessions (M2) | 30 | 3 | 0.0959 | 0.0394 | 0.148 | 30 | 0:0.094 1:0.088 2:0.110 |
| burst/noburst | goodput W1, Poisson only | 30 | 3 | 0.0325 | 0.0146 | 0.0547 | 30 | 0:0.025 1:0.033 2:0.039 |
| burst/noburst | goodput W0, all sessions | 30 | 3 | 0.270 | 0.226 | 0.312 | 30 | 0:0.287 1:0.261 2:0.269 |
| burst/noburst | completed W1, Poisson only (M1) | 30 | 3 | 0.826 | 0.558 | 0.931 | 30 | 0:0.806 1:0.835 2:0.826 |
| burst/noburst | first response p50, W1 | 30 | 3 | 88.4 | 70.5 | 139 | 0 | 0:92.6 1:86.6 2:89.4 |
| burst/noburst | first response p95, W1 | 30 | 3 | 102 | 63.2 | 201 | 0 | 0:101 1:101 2:109 |
| burst/noburst | first response p99, W1 | 30 | 3 | 91.3 | 43.5 | 193 | 0 | 0:91.3 1:91.1 2:95.3 |
| burst/noburst | output tokens/s after the burst | 30 | 3 | 0.855 | 0.478 | 1.03 | 29 | 0:0.832 1:0.861 2:0.860 |
| burst/noburst | uncached prompt tokens/s after | 30 | 3 | 10.2 | 4.29 | 13.0 | 0 | 0:9.87 1:10.4 2:9.77 |
| capped/noburst | goodput W1, all sessions | 30 | 3 | 0.802 | 0.528 | 1.05 | 27 | 0:0.802 1:0.814 2:0.659 |
| capped/noburst | goodput W1, Poisson only | 30 | 3 | 0.736 | 0.476 | 0.939 | 30 | 0:0.723 1:0.754 2:0.601 |
| capped/noburst | completed W1, Poisson only | 30 | 3 | 1 | 1 | 1 | 0 | all 1 |
| capped/noburst | first response p50, W1 | 30 | 3 | 23.8 | 1.04 | 175 | 0 | 0:15.0 1:18.4 2:104 |
| capped/noburst | first response p95, W1 | 30 | 3 | 352 | 67.8 | 548 | 0 | 0:351 1:325 2:468 |
| capped/noburst | output tokens/s after the burst | 30 | 3 | 1.23 | 1.07 | 1.34 | 0 | 0:1.23 1:1.24 2:1.23 |

Absolute values per run (W1): first-response p50 without the burst 0.66 to 2.28 s, with it 65.2 to 233 s; p95 0.79 to 3.35 s
and 102 to 435 s; capped p95 191 to 1,169 s, with 22 to 67% of the window's sessions waiting at the gate (`keys_proposed.tsv`).

### T3. Rescue (9 same-plan pairs on 3 seed values: 300k at 1.35 and 1.65, own pool at 4.0)

| pair | metric | median | min | max | pairs below 1 |
|---|---|---|---|---|---|
| rescue/burst | goodput W1, all | 4.70 | 2.05 | 6.83 | 0 of 9 |
| rescue/burst | goodput W1, Poisson only | 10.8 | 3.47 | 16.2 | 0 of 9 |
| rescue/burst | completed W1, Poisson only | 1.22 | 1.13 | 1.79 | 0 of 9 |
| rescue/burst | first response p95, W1 | 4.43 | 2.63 | 6.77 | 0 of 9 (worse) |
| rescue/burst | output tokens/s after | 1.44 | 1.30 | 2.28 | 0 of 9 |
| rescue/noburst | goodput W1, all | 0.496 | 0.173 | 0.598 | 9 of 9 |
| rescue/noburst | completed W1, Poisson only | 1 | 1 | 1 | 0 of 9 |
| rescue/noburst | first response p95, W1 | 390 | 356 | 604 | 0 of 9 |

The rescue's W1 window contains the 600 to 900 s of trap before the cap engaged (1,800 s; 2,100 s at the own pool), so its
W1 values mix trap and rescue. Its first-response p95 is worse than the uncapped burst run's because the cap holds new
sessions at the gate while the trap drains (29 to 67% waited); its goodput is 2 to 7 times higher.

### T4. Closed loop: completion rate mu(n)/lambda_ref (follow-up hit fraction) against n sessions kept in flight

One 2,700 s run per n, seed 0, 900 s warm-up, all n sessions started at t = 0, no burst; lambda_ref from the registered
calibration of each configuration. Recomputed with `analysis.closed.closed_point`; equal to `mu_curve.json`.

| configuration | cap used | n: mu/lambda_ref (hit) |
|---|---|---|
| 300k (SGLang, A100) | 20 | 16: 2.45 (1.00); 20: 3.13 (1.00); 24: 3.26 (0.95); 32: 1.61 (0.54); 48: 0.68 (0.00); 96: 0.85 (0.00); 300: 1.51 (0.00) |
| own pool 955,757 | 64 | 24: 3.69 (1.00); 48: 6.00 (1.00); 64: 6.67 (1.00); 80: 6.65 (0.99); 96: 1.71 (0.45); 128: 0.93 (0.01); 300: 1.40 (0.00) |
| vLLM, 300k | 20 | 16: 2.67 (1.00); 20: 3.34 (1.00); 24: 3.33 (0.95); 28: 1.81 (0.70); 32: 0.66 (0.09); 40: 0.63 (0.01); 48: 0.67 (0.00); 96: 0.87 (0.00); 300: 1.60 (0.00) |
| Llama-3.1-8B, 300k | 20 | 16: 2.78 (1.00); 20: 3.38 (1.00); 24: 3.27 (0.94); 28: 2.06 (0.75); 32: 0.88 (0.23); 40: 0.62 (0.01); 48: 0.69 (0.00); 96: 0.85 (0.00); 300: 1.67 (0.00) |
| H200, 600k | 48 | 32: 2.20 (1.00); 40: 2.69 (1.00); 48: 3.05 (0.96); 56: 3.00 (0.86); 64: 2.46 (0.70); 72: 2.08 (0.52); 80: 1.54 (0.24); 96: 1.39 (0.15); 300: 1.20 (0.00) |

| configuration | largest n with hits >= 0.9 | smallest n with hits < 0.5 | peak n (mu/lambda_ref) | cap (hits there) | lowest mu/lambda_ref (at n) | mu(300)/lambda_ref |
|---|---|---|---|---|---|---|
| 300k (SGLang, A100) | 24 | 48 (0.54 at 32) | 24 (3.26) | 20 (0.997) | 0.68 (48) | 1.51 |
| own pool 955,757 | 80 | 96 | 64 (6.67) | 64 (1.000) | 0.93 (128) | 1.40 |
| vLLM, 300k | 24 | 32 | 20 (3.34) | 20 (0.996) | 0.63 (40) | 1.60 |
| Llama-3.1-8B, 300k | 24 | 32 | 20 (3.38) | 20 (0.996) | 0.62 (40) | 1.67 |
| H200, 600k | 48 | 80 | 48 (3.05) | 48 (0.964) | 1.20 (300) | 1.20 |

### T5. Criteria fixed before their runs, from the test record (`out/criteria_count.csv`, `out/criteria_totals.txt`)

| kind | counted | met | not met | partial |
|---|---|---|---|---|
| OUTCOME (trap, prevention, rescue, drain, no-drain, loss) | 29 | 26 | 3 | 0 |
| TIMING_PREDICTION (timing, prediction, rule, estimator and calibration criteria of a test's own registration) | 34 | 24 | 10 | 0 |
| tests' own criteria, together | 63 | 50 | 13 | 0 |
| MODEL (simulator and first-principles model predictions; the simulator's level test; recorded bands) | 42 | 16 | 23 | 3 |
| all | 105 | 66 | 36 | 3 |

Second pass: two items the record prints as not met were missing and are now counted (appended as C111 and C112 so that
C001 to C110 keep their ids): C111, the simulator's declared level test (simulated throughput within 15% of the engine's in
each of 8 closed-population cells), not met in either batching mode (appG L31-33), MODEL; C112, the shared-prefix cell's
calibration range fixed before its runs (cache-off uncached token rate 10,659.97 against [10,700, 11,250] tokens/s; appG
L260, L388-391), TIMING_PREDICTION. C112 belongs to a test with no result yet (record Part 4); it is counted because the
record prints the miss, which can only lower the met share. No other item of Part 4 is listed.

Unit: one item as the record lists it (a criterion at one rate, pool or level where the record gives a verdict there; one
item of the predictions lists). 7 further items are listed but not counted because the record says they were fixed after a
run started or ended, or have no verdict (C040 the escape test, stopped; C047 F7B level crossing, not read; C060
per-request criteria on the deep-cut runs, d20; C091, C092 simulator items pushed after their runs started, d5; C095 arrival-stop model
numbers computed after the runs; C096 BASIN-1 model rule pushed after some runs ended, d6). Tests' own criteria not met (13):
burst trap rule at Llama-3.1-8B 1.35; vLLM mechanism check; MIRROR secondary
wave time (1 of 6); 15-minute tool slowdown; TOOLSLOW-W per-run slope check; BASIN-2 primary (Brier); level-crossing
predictor at 150k; fresh-seed edge replication; F7B at 1.35; F7B repeat pairs; per-request (b) at the own pool (bracket
runs, reported beside the bracket's conclusion, d20); deep-cut timing at 0.15; shared-prefix calibration range. Judgment
calls a checker should look at:
the per-request criteria are counted on the fresh-seed runs and on both bracket halves (12 items; d20 says that on the
bracket they decide nothing); the MODEL items "trap-state scores 4 of 5" (C031), the D15 fluid verdict (C033) and "the 30 s
tool slowdown" (C110) may overlap; the rescue row's "release times missed" and the model list's "release times in 4 of 9"
are counted once (C109). Without the 8 bracket per-request items the tests' own criteria are 55 counted, 43 met, 12 not met
(keys OPCRITRULNOBRK*). Unit of the simulator's predicted passes: C079 lumps the 9 rates other than Llama-3.1-8B 1.35 into
one item while its one miss (C080) is a separate item; split into 9 items, MODEL is 50 counted, 24 held (keys
OPCRITMODSPLIT*). MIRROR's primary reversal is classed TIMING_PREDICTION, not OUTCOME; this changes no total of the tests'
own criteria.

## 3. The closed-loop reading (post hoc; calibration runs)

What it shows (second pass, after the check). A client that keeps a fixed number n of sessions in flight, each replaced
when it ends, with all n sessions started together at t = 0 and no other burst: the follow-up hit fraction was at least
0.96 (OPCLHITCAPMIN; 0.964 on the H200 at its cap of 48) at every n run up to the cap in all five configurations, and at
least 0.9 up to n = 24 in the three 300,000-token configurations (cap 20), 48 on the H200 at 600,000 tokens (cap 48) and
80 at the own pool (cap 64). So n somewhat above the cap also kept its hits: 0.95 at n = 24 at 300k, 0.94 to 0.95 on vLLM
and Llama-3.1-8B, 0.99 at n = 80 at the own pool, 0.86 at n = 56 on the H200. At and above a measured boundary the hits
were lost: from n = 32 in the three 300k configurations at most 0.55 (OPCLHITLOST300, rounded up; 0.5418 at n = 32 in the
standard configuration, 0.09 vLLM, 0.23 Llama), from n = 80 on the H200 at most 0.24, from n = 96 at the own pool at most
0.45 (OPCLHITLOSTALL = 0.55 over all five), and 0 at n = 300 everywhere. The caps the paper uses (20, 64, 20, 20, 48) sit
at or below the largest n that kept its hits, which is how they were chosen (the smallest n whose throughput reached 0.95
of the closed curve's peak). What follows: a client whose n never exceeds the cap never has a session held by the cap; for
such a client the cap does nothing. The completion rate mu(n) fell below lambda_ref in every 300k configuration (lowest 0.62 to
0.68 lambda_ref, at n = 40 to 48; OPCLMUMIN300) and at the own pool at n = 128 (0.93 lambda_ref; OPCL-OWN-MIN); on the
H200 it never fell below lambda_ref (lowest 1.20 at n = 300). (Third pass: the second pass said "only at 300k", which the
own pool's n = 128 contradicts; corrected here, in the key's note and in App. H.)

What it does not show. These were calibration runs, with no criteria fixed for this reading; they decided no test's
outcome, but the simulator's and the first-principles model's predictions of their curves are scored in the record (C090,
C103, C111, all not met). Each n
has ONE run, seed 0 only, of 2,700 s with 1,800 s measured. All n sessions start at once at t = 0: that synchronized start
is itself a burst of n sessions (300 at n = 300, more than the burst tests' 200), so the loss above the boundary may have
been caused by the start rather than by steady concurrency; these runs cannot separate the two. The start also biases the
measured rate (the project's own note in `analysis/closed.py`: on the simulator +65% at n = 300, +18% at n = 100, 9 to 25%
low at n = 22 to 30, where mu(n) is also bistable). There is no burst after the start and no other perturbation, so whether
a closed-loop client at n <= cap stays good after a later burst or slowdown, and whether the loss above the boundary persists
past 2,700 s or reverses, is not measured. The knee's location is read off a coarse grid (no n between 32 and 48 at the standard 300k; none between 24 and
48 at the own pool). Nothing here tests the theorems; mu below lambda_ref at 300k is the "cliff" of the closed curve that the
simulator's predictions missed (record part 3), read from the same runs.

## 4. The seed-level statement (`out/seed_level.txt`)

Burst tests: 5 configurations, 10 configuration-rate pairs, 3 seed values (0, 1, 2), 30 pairs. In each seed value, in all
10 of its configuration and rate pairs, the run with the burst ended at zero follow-up hits while the run without it and the
capped run kept them (end-state hit check over [5,700, 8,700) s: burst 0.000 in all 30; no burst >= 0.989; capped >= 0.997).
This is the end-state check, not the registered trap rule: that rule, with its slope clause, called 23 of the 30 burst runs
trapped and was not met at Llama-3.1-8B 1.35 (appG L81-82). An exact
one-sided sign test with the seed value as the unit gives p = 1/8 (two-sided 1/4), the least 3 units allow; with the 5
configurations as units 1/32. These are the existing keys PAIRE2SEED and PAIRE2CELL: no new value.

One sentence for Sec. 2 in place of the pair-level p-value (S1 below).

## 5. What the logs cannot give

- A client-side time to first token: the client was non-streaming ("stream": False) and asked for exactly 100 output tokens;
  `t_headers` arrives within 3 ms of `t_complete`. "First response" is the completion of the whole first reply. TTFT p50/p99
  as an operator would read it on a streaming client cannot be computed from these logs.
- The engine's TTFT and ITL in the window after the burst: the histograms exist only as start and end snapshots, so only
  whole-run bucket bounds (D6), and the bucket edges are coarse (100 to 200 s is one bucket on SGLang).
- Goodput under a deployment's own SLO: B here is BASE's rule (2 x the no-burst p95 service time, 60 to 206 s), a relative
  target, not an absolute SLO; any absolute TTFT-style SLO would need streaming.
- Any cost with real prompts, shared prefixes, or variable decode lengths (synthetic token ids, decode fixed at 100), more than
  one GPU, or routed replicas.
- Seed-level variation beyond 3 values for the burst tests (SEEDS, 10 new values, has no result and was not opened).
- A closed-loop test: no closed-population run had a burst, criteria, more than one seed, or more than 2,700 s (Sec. 3).
- Whether a client would retry or time out: the client never cancels a session; a deployment with timeouts would turn the
  long first responses into errors, which these runs do not show.

## 6a. What the paper now prints (second pass, 2026-11-30; all post hoc; every value a key of make_claims.py)

The proposals S1 to S6 below are kept as first written; the check found S1, S2, S4 and S5 not supported as written. The
paper prints these revised forms (anonymous build: main text ends 10.0 column-lines before the end of page 8, as before):
- Third pass (2026-11-30, after the check found the burst-arm median counted the burst's 200 sessions): `operator_metrics.py` adds W1base_fr_p50/p95/censored (shared Poisson sessions only) and the pair metric fr_p50_W1_base, every earlier column of per_run.csv, pairs.csv, pairs_summary.csv and summary.csv unchanged as text; `make_keys.py` adds OPFRP50PBURST 70.6--259 s, OPFRP50PNOBURST 0.66--2.28 s (equal to OPFRP50NOBURST: no-burst runs have only shared sessions), OPFR50P{BN,CN,RB,RN} with OPN1FR50P* (burst/no burst 106 (85.7--149), 0 of 30 below 1; no censored session); sec1's cost sentence now prints OPFRP50PBURST and OPFR50PBN over the shared sessions of the 30 pairs (OPFRP50BURST stays in App. H's text, labelled as counting the burst's sessions; App. H's pair table gains the shared-sessions row); main text still ends 10.0 column-lines before the end of page 8.
- sec1, "What does it cost?" (replaces the 26-minute clause of the first burst test): the per-run median wait for a first
  complete reply of sessions arriving in the 80 minutes from the burst on, OPFRP50BURST against OPFRP50NOBURST, in the 30
  same-seed pairs; "the cap's price is waiting at its gate" kept.
- sec3, "Post hoc: what the trap costs and how long it lasted" (replaces the "at least 20 times as long ... nine of twelve"
  sentence; "Beyond the first test (Sec. intro)" dropped): the shared (Poisson) sessions of the 30 pairs arriving in that
  window kept OPGPUTPBN of the no-burst run's goodput. Only this goodput definition is in the main text. The removed
  sentence's values stay in App. H Sec. appH:cost (which covers the trace-fitted configuration too).
- sec2 (replaces the pair-level p-value sentence): seed value as the unit, the end-state outcome named (burst run at zero
  hits, no-burst and capped runs kept them, in all 10 pairs of each seed), p = PAIRE2SEED, PAIRE2CELL; PAIRE2 now only in
  App. G (its line there also names capped against burst).
- sec1, after the unit of evidence (replaces "Several criteria were not met; Table lists every one."): of the tests'
  OPCRITRULN (63) criteria fixed before their runs OPCRITRULMET (50) met, OPCRITRULNOT (13) not; OPCRITMODMET (16) of
  OPCRITMODN (42) predictions of the simulator and model held; counted post hoc; App. G.
- sec1 Scope (replaces "harnesses that keep a fixed number of sessions in flight are not covered"): only calibration runs
  (one per n, all started at once, no later burst); hit fraction at least OPCLHITCAPMIN (0.96) for n up to the cap, which
  then holds no session, and at most OPCLHITLOST300 (0.55) from n = OPCLFROM300 (32) at 300,000 tokens.
- Paid for by: the shorter forms above and, in sec1 "Relation to prior work", the clause "and certifies a cap; on engines it
  adds a bracket of where the trap drains at two pool sizes in 12-hour runs and a rescue by a cap that only holds new
  sessions", each part of which the same section already states (L32; the operator paragraph's 12-hour cuts and 9 of 9
  rescue).
- App. H Sec. appH:serving (new): definitions, Tables appH:tab-serving, appH:tab-servingpairs, appH:tab-closed, and two
  reading paragraphs (S6's content, the rescue, and the closed-population reading of Sec. 3 with what it does not show).
- App. G: a totals paragraph and Table appG:tab-tally (with the unit, the excluded items, the two alternative readings and
  the possible overlap).

Third pass (after the second check): Scope again says such harnesses are not covered by our tests ("which then holds no
session" dropped); the cost sentence is over the 30 burst runs, the burst's sessions included, per run, pointing to App. H;
App. G's 2^-30 carries its caveat; App. H's mu-below-lambda_ref sentence and the "no criteria" wording corrected. Record:
`v4/plan/LEAN_RECORD_2026-11-30.md`, "Fifth edit".

## 6. Sentences the paper may print (first pass; superseded by 6a)

Line budget: the main text has no spare line. Each sentence below names the existing sentence it replaces; none may be added
without that replacement or an equal cut.

S1 (theory reviewer; replaces sec2.tex L51-54, "Post hoc, exact one-sided sign tests on the pairs give $p=\num{PAIRE2}$ ...
gives the other tests' sign tests."; about the same length; uses only existing keys):
"Post hoc, taking the seed value as the unit (each of the 3 agrees in all 10 of its configuration and rate pairs, burst
against no burst and capped against burst), an exact one-sided sign test gives $p=\num{PAIRE2SEED}$, the least 3 units allow,
and \num{PAIRE2CELL} with configurations as units; App.~\ref{app:registrations} gives the pairs and the other tests."
Sources: PAIRE2SEED, PAIRE2CELL (paired_tests.py); the 10 of 10 per seed: out/seed_level.txt and the printed 30/30 counts.
PAIRE2 (2^-30) stays in App. G with both beside it, as its key note requires.

S2 (serving reviewer, cost; replaces the post hoc cost clause of sec1.tex L48-50 "Post hoc: in the first burst test (...)
took a median of 26 minutes, against about one minute under a cap or with no burst"; keep "the cap's price is waiting at
its gate"):
"Post hoc, over the 30 same-seed pairs of the burst tests (3 seed values), the trap cut goodput (sessions completed within
twice the no-burst run's 95th-percentile service time) to \num{OPGPUTBN} of the run without the burst, and the median time
from a session's arrival to its first complete reply rose from \num{OPFRP50NOBURST} to \num{OPFRP50BURST}"
Keys: OPGPUTBN = 0.10 (0.04--0.15); OPFRP50NOBURST = 0.66--2.28 s; OPFRP50BURST = 65.2--233 s. Removing the 26-minute
figure from Sec. 1 changes no value (it stays in App. measurements); if the author keeps it, S2 goes to sec3.tex instead (S3).

S3 (serving reviewer, tokens lost; replaces in sec3.tex L63-65 "over the burst tests the median session arriving 30 to 96
minutes after the burst took at least 20 times as long as under the cap in nine of twelve configuration and rate pairs, and
in the other three more than half had not finished when the run ended"):
"over the 30 pairs (3 seed values) of the burst tests, after the burst the run with the burst served \num{OPOTOKBN} of the
output tokens per second of the run without it while prefilling \num{OPUTOKBN} times as many uncached prompt tokens, and
kept \num{OPGPUTPBN} of the goodput of the sessions both runs share"
Keys: OPOTOKBN = 0.85 (0.48--1.03), 29 of 30 below 1; OPUTOKBN = 10.19 (4.29--13.00); OPGPUTPBN = 0.03 (0.01--0.05).
Note: the replaced sentence's "twelve" pairs include the trace-fitted configuration, which this analysis did not open.

S4 (serving reviewer, closed loop; replaces nothing in the main text unless the author cuts an equal amount; natural home
sec5.tex after "set by a throughput formula ... not by Theorem~\ref{thm:cap}.", or sec7 Scope; otherwise App. measurements):
"Post hoc, in the calibration runs that keep $n$ sessions in flight (one 2,700\,s run per $n$, one seed, no burst), follow-ups
kept at least 90\% hits up to $n=24$ at 300,000 tokens, 48 at 600,000 and 80 at the own pool, and at most \num{OPCLHIT32MAX}
from $n=32$, 80 and 96: a client that keeps no more sessions in flight than the cap is never held by it, and one that keeps
more lost its hits without a burst."
Keys: OPCLKEEP*, OPCLLOSE*, OPCLHIT32MAX = 0.54. (The 600,000-token value is the H200's; say "on the H200" if the space allows.)

S5 (empirical reviewer; replaces sec1.tex L38-39 "Several criteria were not met; Table~\ref{tab:registered} lists every
one."; about one line longer, so it must be paid for):
"Post hoc, of the tests' \num{OPCRITRULN} criteria fixed before their runs \num{OPCRITRULMET} were met and \num{OPCRITRULNOT}
were not, and \num{OPCRITMODMET} of \num{OPCRITMODN} model predictions held; App.~\ref{app:registrations} lists each."
Keys: 62, 50, 12, 16, 41 (with 3 partial counted as not held). It must point to App. G, not Table 1: Table 1 sends the
completion-reversal test's miss to App. G (table1.tex L91).

S6 (appendix only, the cap's cost in the window after the burst):
"Post hoc, over W1 = [1,200, 6,000)\,s of arrival, the capped runs completed every session the run without the burst completed
and kept \num{OPGPUTCN} of its goodput, while \num{OPWAITCAPPED} of sessions waited at the gate and the 95th-percentile time
to a first complete reply was \num{OPFRP95CAPPED} (\num{OPFRP95NOBURST} without the burst)."
Keys: OPGPUTCN 0.80 (0.53--1.05), 27 of 30 below 1; OPWAITCAPPED 22--67%; OPFRP95CAPPED 191--1,169 s; OPFRP95NOBURST 0.79--3.35 s.

## 7. What must not be said

- No "TTFT" for the client numbers: they are the completion of the first whole reply (non-streaming). The engine TTFT is
  whole-run bucket bounds, reported only; never a ratio of bucket bounds.
- Never "the trap costs X% of throughput" without the window and the variant: completed sessions per hour over all sessions
  is HIGHER in the burst runs at most points (they carry 200 extra sessions); only goodput and Poisson-only counts fall.
- The same for the rescue: the W1 shares here (OPWAITRESCUE 29 to 67% per run; medians 35%, 38%, 66%) are not sec5's
  printed 27%, 31% and 68%, which are over the Poisson sessions arriving in [3,000, 7,000) s.
- Never "the cap is redundant" for a client above the cap, and never "without a burst" for the closed populations: their
  synchronized start is a burst of n sessions.
- Never juxtapose the W1 gate-wait shares here (22 to 67% capped) with sec5's printed "0 to 3% of sessions waited" without
  the windows: the printed shares are over the Poisson sessions arriving in [3,000, 7,000) s, 30 to 97 minutes after the
  burst (`analysis_2026-11-27/session_cost/summary.csv`, gated_share_med 0 to 0.12 for the capped runs), these over all
  sessions arriving in [1,200, 6,000) s, which includes the burst's own queue. Neither contradicts the other.
- Never "the cap costs nothing": in W1 the capped runs' p95 first complete reply was 191 to 1,169 s against 0.79 to 3.35 s
  without the burst, and their goodput 0.53 to 1.05 of it.
- Never "closed-loop clients are immune" or "the cap is redundant" in general: only that a client whose n stays at or below the
  cap is never held by it; nothing was perturbed, one seed, one run per n, 2,700 s, transient-biased start.
- Never call the closed-loop reading, the goodput target B or any value here registered, a criterion, or a test with
  criteria; never "confirmed", "validated", "preregistered"; no p-value on the operator metrics.
- Never 2^-30 alone, or as the headline; never pairs called independent; the seed-level p is 1/8 and is a floor.
- Never cite the criteria totals as exact without the unit and the judgment calls (Sec. 2 T5): "of the tests' 62 criteria" is
  the tally of this file, not a number the record prints.
- Never name the BASE test's results: BASE has no runs; only its definitions are borrowed.
- Anonymous form: no names, no cluster or node names, no reference to the earlier arXiv version.

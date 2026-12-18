# Operating-regime study: results (production, 2026-11-30)

**This is a MODEL study, not an engine test.** The calibrated simulator (`src/prefixmeta`, unchanged; `configs/r6_predict.yaml`
for the 300,000-token pool, `configs/r8_native_predict.yaml` for the engine's own pool of 955,757 tokens; `fcfs_lru`, `mixed`)
was driven by session arrivals whose time-varying intensity follows four public LLM-serving arrival traces, at provisioning
levels set as multiples of the simulator's all-miss rate. No number here is an engine measurement. "Calibrated simulator" here
is not model K, which the paper calls "the calibrated model".

**Provenance.** Plan `PLAN_REGIME.md` (fixed before the manifest). Plan, scripts and derived traces at commit `69e2f25b`
(`git_head_at_manifest` in `runs/production/manifest.json`, SHA-256 `d75d41f8...4037601`). Run on this PC 2026-11-30 15:25 to
18:22 CST, `scripts/run_regime.py run production.json --workers 5` (half of the 10 cores), 177 min, mean 2.1 s per run. 25,920
runs planned: 25,470 done, 450 infeasible (thinned arm, recorded and not run, as the plan specifies), 0 errors
(`runs/production/progress.log`). Tables: `scripts/tabulate.py production` -> `results/production/TABLES.md` (R0 to R5, full),
`cells.csv` (360 cells), `runs.csv` (25,920 rows). Compact views below: `scripts/compact_tables.py production` ->
`results/production/COMPACT.md` (a re-layout of `cells.csv`, no new numbers). Figure: `scripts/fig_regime.py production` ->
`fig/regime_production.pdf`, `fig/regime_production.png`. Commits after `69e2f25b` on the branch during the run
(`00c58b9b` to `fb2b0ba3`) touch only the paper's text, not `src/`, `configs/` or this folder.

## Headline

In the calibrated simulator, an engine sized at 70% of its warm-cache capacity (mean load 1.40x the all-miss rate at the
300,000-token pool, 4.55x at the engine's own pool) never entered the trap under Poisson arrivals, but spent 6% to 72% of the
simulated day trapped at 300,000 tokens and 12% to 78% at 955,757 tokens when the same mean load followed the shape of a real
arrival trace (46% and 70% on the Copilot agent-session trace), and for the Copilot trace the daily cycle alone reproduces this.
The engine tests' session cap removed every trapped window (0 of 12,735 capped runs had one), at the cost of a wait for admission
that grows with the trace's burstiness (median of the per-run mean 1 s on Copilot, 946 s on BurstGPT, at 1.40x and 300,000 tokens).

## Figure

`fig/regime_production.pdf` / `.png`. One panel per pool (rows) and trace (columns): mean fraction of the scored simulated day
spent trapped against the mean load (bottom axis, x all-miss rate; top axis, utilisation of the from-empty cache-on edge `C_on`),
with the 95% bootstrap band over offsets. Blue: the trace's shape (primary arm); grey: the Poisson control at the same mean;
solid: no cap; dashed: the cap (20 sessions at 300,000, 64 at 955,757). The capped curves and, at 955,757, the Poisson curve are
all at 0 and lie on top of each other. Vertical lines: 1x all-miss and `C_on` (2.0x at 300,000; at 955,757 `C_on` = 6.5x is off
the plotted range). Caption text to keep: "Calibrated simulator, model study; not an engine test."

## Tables

### R1 and R2 (compact). Fraction of the scored day trapped; the cap

n = 80 runs per cell (16 day offsets x 5 seeds for traces; 80 seeds for Poisson); BurstGPT >= 50k = the plan's fixed sub-row
(4 offsets x 5 seeds = 20). Entries: mean [95% bootstrap over offsets, or runs for Poisson] {P(any trapped window)}. Utilisation
= level / `C_on` (edge). The 30% / 50% / 70% headroom levels are 1.40 / 1.00 / 0.60 (300,000) and 4.55 / 3.25 / 1.95 (955,757).

**No cap, pool 300,000**

| level (x all-miss) | util. of C_on | Poisson | Copilot | Azure code | Azure conv | BurstGPT | BurstGPT >=50k days |
|---:|---:|---|---|---|---|---|---|
| 0.6 | 0.30 | 0.00 [0.00, 0.00] {0.00} | 0.00 [0.00, 0.00] {0.00} | 0.01 [0.00, 0.04] {0.05} | 0.00 [0.00, 0.00] {0.00} | 0.16 [0.09, 0.23] {0.66} | 0.03 [0.00, 0.09] {0.30} |
| 0.8 | 0.40 | 0.00 [0.00, 0.00] {0.00} | 0.02 [0.00, 0.07] {0.05} | 0.04 [0.00, 0.12] {0.12} | 0.00 [0.00, 0.00] {0.00} | 0.40 [0.29, 0.50] {0.89} | 0.19 [0.12, 0.25] {0.80} |
| 1 | 0.50 | 0.00 [0.00, 0.00] {0.00} | 0.12 [0.00, 0.30] {0.14} | 0.13 [0.04, 0.25] {0.31} | 0.00 [0.00, 0.00] {0.00} | 0.55 [0.45, 0.67] {0.96} | 0.43 [0.23, 0.73] {1.00} |
| 1.25 | 0.62 | 0.00 [0.00, 0.00] {0.00} | 0.26 [0.10, 0.46] {0.31} | 0.42 [0.27, 0.57] {0.80} | 0.02 [0.00, 0.07] {0.03} | 0.67 [0.58, 0.75] {1.00} | 0.57 [0.43, 0.79] {1.00} |
| 1.4 | 0.70 | 0.00 [0.00, 0.00] {0.01} | 0.46 [0.31, 0.62] {0.61} | 0.50 [0.36, 0.66] {0.91} | 0.06 [0.02, 0.10] {0.12} | 0.72 [0.64, 0.81] {1.00} | 0.71 [0.51, 0.90] {1.00} |
| 1.5 | 0.75 | 0.03 [0.00, 0.06] {0.04} | 0.57 [0.41, 0.73] {0.78} | 0.58 [0.43, 0.73] {0.96} | 0.09 [0.03, 0.17] {0.17} | 0.75 [0.66, 0.84] {1.00} | 0.72 [0.53, 0.90] {1.00} |
| 2 | 1.00 | 0.43 [0.35, 0.50] {0.75} | 0.84 [0.75, 0.93] {1.00} | 0.73 [0.60, 0.84] {1.00} | 0.65 [0.54, 0.77] {0.96} | 0.78 [0.70, 0.86] {1.00} | 0.75 [0.57, 0.95] {1.00} |
| 2.5 | 1.25 | 0.94 [0.92, 0.95] {1.00} | 0.91 [0.86, 0.96] {1.00} | 0.81 [0.72, 0.90] {1.00} | 0.87 [0.80, 0.93] {1.00} | 0.81 [0.75, 0.87] {1.00} | 0.82 [0.68, 0.94] {1.00} |
| 3 | 1.50 | 0.99 [0.98, 0.99] {1.00} | 0.95 [0.91, 0.99] {1.00} | 0.86 [0.77, 0.93] {1.00} | 0.95 [0.91, 0.98] {1.00} | 0.84 [0.78, 0.91] {1.00} | 0.91 [0.84, 0.97] {1.00} |

**No cap, pool 955,757**

| level (x all-miss) | util. of C_on | Poisson | Copilot | Azure code | Azure conv | BurstGPT | BurstGPT >=50k days |
|---:|---:|---|---|---|---|---|---|
| 0.6 | 0.09 | 0.00 [0.00, 0.00] {0.00} | 0.00 [0.00, 0.00] {0.00} | 0.00 [0.00, 0.00] {0.00} | 0.00 [0.00, 0.00] {0.00} | 0.04 [0.00, 0.10] {0.12} | 0.00 [0.00, 0.00] {0.00} |
| 1 | 0.15 | 0.00 [0.00, 0.00] {0.00} | 0.00 [0.00, 0.00] {0.00} | 0.00 [0.00, 0.00] {0.00} | 0.00 [0.00, 0.00] {0.00} | 0.11 [0.02, 0.24] {0.24} | 0.00 [0.00, 0.00] {0.00} |
| 1.5 | 0.23 | 0.00 [0.00, 0.00] {0.00} | 0.00 [0.00, 0.00] {0.00} | 0.00 [0.00, 0.00] {0.00} | 0.00 [0.00, 0.00] {0.00} | 0.31 [0.17, 0.44] {0.59} | 0.03 [0.00, 0.10] {0.25} |
| 1.95 | 0.30 | 0.00 [0.00, 0.00] {0.00} | 0.00 [0.00, 0.00] {0.00} | 0.06 [0.00, 0.18] {0.06} | 0.00 [0.00, 0.00] {0.00} | 0.52 [0.38, 0.66] {0.82} | 0.24 [0.06, 0.43] {0.60} |
| 2.5 | 0.38 | 0.00 [0.00, 0.00] {0.00} | 0.06 [0.00, 0.18] {0.06} | 0.06 [0.00, 0.19] {0.12} | 0.00 [0.00, 0.00] {0.00} | 0.67 [0.53, 0.79] {0.95} | 0.56 [0.32, 0.80] {1.00} |
| 3 | 0.46 | 0.00 [0.00, 0.00] {0.00} | 0.12 [0.00, 0.31] {0.12} | 0.20 [0.09, 0.35] {0.47} | 0.00 [0.00, 0.00] {0.00} | 0.72 [0.61, 0.82] {1.00} | 0.69 [0.49, 0.89] {1.00} |
| 3.25 | 0.50 | 0.00 [0.00, 0.00] {0.00} | 0.14 [0.00, 0.32] {0.14} | 0.36 [0.21, 0.51] {0.71} | 0.00 [0.00, 0.00] {0.00} | 0.73 [0.64, 0.83] {1.00} | 0.70 [0.51, 0.89] {1.00} |
| 4 | 0.62 | 0.00 [0.00, 0.00] {0.00} | 0.42 [0.24, 0.62] {0.50} | 0.52 [0.36, 0.68] {0.88} | 0.04 [0.00, 0.11] {0.04} | 0.76 [0.67, 0.85] {1.00} | 0.73 [0.56, 0.91] {1.00} |
| 4.55 | 0.70 | 0.00 [0.00, 0.00] {0.00} | 0.70 [0.52, 0.86] {0.88} | 0.62 [0.48, 0.75] {1.00} | 0.12 [0.03, 0.25] {0.20} | 0.78 [0.71, 0.85] {1.00} | 0.76 [0.61, 0.92] {1.00} |

**With the cap** (static FIFO session gate from t = 0; 20 at 300,000, 64 at 955,757). Fraction trapped is 0.00 in every capped
cell (0 of 12,735 capped runs had a trapped window). Entries: wait to first admission, P50 over runs of the per-run mean, s /
sessions still in the system at the end of the day, P50 (their wait is not in the mean). Done per hour with the cap (P50) is at or
above the no-cap value in every cell but one, where it is 0.25 per hour lower (Copilot, 1.0x, 300,000; `TABLES.md` R2).

| pool, level | Poisson | Copilot | Azure code | Azure conv | BurstGPT | BurstGPT >=50k days |
|---|---|---|---|---|---|---|
| 300,000, 1.0 | 0 / 6 | 0 / 5 | 1 / 5 | 0 / 6 | 301 / 6 | 27 / 11 |
| 300,000, 1.4 | 0 / 9 | 1 / 8 | 78 / 9 | 0 / 9 | 946 / 12 | 336 / 17 |
| 300,000, 2.0 | 1 / 13 | 205 / 9 | 2,794 / 15 | 5 / 13 | 4,716 / 254 | 1,827 / 254 |
| 300,000, 2.5 | 11 / 18 | 3,325 / 76 | 5,023 / 1,150 | 221 / 27 | 7,078 / 2,042 | 3,433 / 1,399 |
| 300,000, 3.0 | 707 / 297 | 5,332 / 1,446 | 7,161 / 3,390 | 2,081 / 583 | 11,948 / 3,833 | 4,990 / 2,391 |
| 955,757, 3.25 | 0 / 22 | 0 / 17 | 23 / 18 | 0 / 20 | 771 / 35 | 229 / 42 |
| 955,757, 4.0 | 0 / 27 | 1 / 23 | 707 / 22 | 0 / 27 | 2,217 / 51 | 671 / 73 |
| 955,757, 4.55 | 0 / 33 | 48 / 23 | 2,188 / 33 | 0 / 32 | 3,540 / 248 | 1,371 / 290 |

All levels: `results/production/COMPACT.md`; P95 of the window waits and done per hour with P10-P90: `TABLES.md` R2. At 300,000
and 2.5x to 3.0x (above what the cap carries, `mu(20)` = 2.5x to 3.1x) the gate queue grows through the day on every source.

### Exits (R1, column "episodes ended in run")

Without the cap, an episode ends within the day almost only when the arrival rate falls below the all-miss rate: the P50 rate over
the 3,000 s before an exit is 0.02x to 0.71x in every cell that has exits but one (Copilot, 2.5x / 300,000: 1 exit, at 1.27x). At 300,000: Copilot 4 of 11 episodes ended at 1.0x,
1 of 25 at 1.25x, 0 of 49 at 1.4x, 0 of 62 at 1.5x; Azure code 2 of 75 at 1.4x; BurstGPT 19 of 99 at 1.4x. At 955,757 no episode
on the Copilot or either Azure trace ended within the day at any level (for example Copilot 0 of 70, Azure code 0 of 80 at
4.55x); BurstGPT 0 to 20 per cell, P50 rate before exit 0.02x to 0.17x. Episodes that did not end are "not ended within the simulated day".

### R3. Real shape minus Poisson (fraction trapped; reading by the plan's fixed rule)

No cap. Headroom levels in bold. Full table with delta P(any trap): `TABLES.md` R3. With the cap every delta is 0.00 [0.00, 0.00]
("no different") in every cell.

| pool | level | Copilot | Azure code | Azure conv | BurstGPT | BurstGPT >=50k |
|---|---:|---|---|---|---|---|
| 300,000 | **0.6** | 0.00 no different | 0.01 no different | 0.00 no different | 0.16 [0.09, 0.24] adds | 0.03 no different |
| 300,000 | 0.8 | 0.02 no different | 0.04 no different | 0.00 no different | 0.40 [0.30, 0.50] adds | 0.19 [0.12, 0.25] adds |
| 300,000 | **1.0** | 0.12 [0.00, 0.30] inconclusive | 0.13 [0.04, 0.26] adds | 0.00 no different | 0.55 [0.44, 0.67] adds | 0.43 [0.23, 0.73] adds |
| 300,000 | 1.25 | 0.26 [0.11, 0.44] adds | 0.42 [0.27, 0.58] adds | 0.02 no different | 0.67 adds | 0.57 adds |
| 300,000 | **1.4** | 0.46 [0.31, 0.62] adds | 0.50 [0.36, 0.65] adds | 0.05 [0.02, 0.10] adds | 0.72 [0.64, 0.81] adds | 0.70 [0.51, 0.90] adds |
| 300,000 | 1.5 | 0.55 adds | 0.55 adds | 0.07 [-0.01, 0.16] inconclusive | 0.72 adds | 0.69 adds |
| 300,000 | 2.0 | 0.41 adds | 0.29 adds | 0.22 adds | 0.35 adds | 0.32 adds |
| 300,000 | 2.5 | -0.03 no different | -0.13 [-0.22, -0.04] removes | -0.07 [-0.14, -0.01] removes | -0.13 removes | -0.12 [-0.26, 0.00] inconclusive |
| 300,000 | 3.0 | -0.03 no different | -0.13 removes | -0.04 [-0.07, -0.01] removes | -0.14 removes | -0.08 removes |
| 955,757 | 0.6 to 1.5 | 0.00 no different | 0.00 no different | 0.00 no different | 0.04 no diff. (0.6); 0.11 adds (1.0); 0.31 adds (1.5) | 0.00 to 0.03 no different |
| 955,757 | **1.95** | 0.00 no different | 0.06 [0.00, 0.18] inconclusive | 0.00 no different | 0.52 [0.38, 0.66] adds | 0.24 [0.06, 0.43] adds |
| 955,757 | 2.5 | 0.06 inconclusive | 0.06 inconclusive | 0.00 no different | 0.67 adds | 0.56 adds |
| 955,757 | 3.0 | 0.12 inconclusive | 0.20 [0.09, 0.34] adds | 0.00 no different | 0.72 adds | 0.69 adds |
| 955,757 | **3.25** | 0.14 [0.00, 0.32] inconclusive | 0.36 [0.20, 0.52] adds | 0.00 no different | 0.73 [0.64, 0.84] adds | 0.70 [0.51, 0.89] adds |
| 955,757 | 4.0 | 0.42 [0.23, 0.62] adds | 0.52 adds | 0.04 no different | 0.76 adds | 0.73 adds |
| 955,757 | **4.55** | 0.70 [0.52, 0.85] adds | 0.62 [0.48, 0.75] adds | 0.12 [0.03, 0.26] adds | 0.78 [0.71, 0.86] adds | 0.76 [0.61, 0.92] adds |

Above `C_on` at 300,000 (2.5x, 3.0x) the real shapes remove trapped time against Poisson (the troughs of the day drain the trap,
where Poisson stays above the all-miss rate all day): it reads "removes" on Azure code, Azure conversation and BurstGPT, "no
different" on Copilot.

### R4. What drives it (no cap; full table `TABLES.md` R4)

- **Copilot, hourly arm** (3,610-s smoothing, daily shape only): "reproduces primary" at all 18 (pool, level) cells, for example
  -0.02 [-0.26, 0.21] at 1.4x / 300,000 and -0.03 [-0.28, 0.22] at 4.55x / 955,757. By the plan's rule the daily cycle drives the
  Copilot result; minute-scale bursts add nothing resolvable at this n. An autoscaler or a peak-hour sizing acting on hours would
  remove it (in this model).
- **Copilot, thinned arm** (raw 10-s counts thinned, the trace's own short-scale clustering kept; paired): "no different" in 17 of
  18 cells; "removes" -0.03 [-0.06, -0.00] at 4.55x / 955,757. 450 runs infeasible (p > 1, weekend days at high levels), as planned.
- **Copilot, global arm** (whole-trace scaling, weekday and weekend levels kept): "adds" at 3.0x and 3.25x / 955,757 (+0.28, +0.34),
  "removes" at 2.5x and 3.0x / 300,000 (-0.21 each), "inconclusive" at 1.0, 1.25, 1.4, 2.0 / 300,000 and 4.0, 4.55 / 955,757, "no
  different" elsewhere. Keeping the day-to-day level moves trapped time onto the busy weekdays.
- **BurstGPT, hourly arm**: "reproduces primary" in 8 of 18 cells (1.25x to 3.0x at 300,000 except 1.4x; 0.6x, 4.0x, 4.55x at
  955,757); "remainder: minute-scale shape" in the other 10, every one with a negative point estimate (-0.05 to -0.10) and an
  interval that contains 0. By the plan's rule that remainder is minute-scale shape, which includes the trace's residual counting
  noise (assumption h) and, on BurstGPT, the empty stretches of the thin days (assumption g).
- **1,000-s stuck span** (re-scoring, no new runs): mean fraction trapped rises by 0.00 to 0.03 in every cell of the primary arm and
  the Poisson control (largest: BurstGPT >= 50k at 1.25x / 300,000, 0.57 -> 0.60); it never falls. The 3,000-s rule's late labelling
  (assumption f) does not change any reading.

### R5. By peak-hour utilisation (primary and Poisson, no cap, all levels pooled)

Bins of the day's largest 1-h arrival rate / `C_on` (edge). P(any trap) / mean fraction trapped (n runs):

| pool | source | [0, 0.5) | [0.5, 0.7) | [0.7, 0.9) | [0.9, 1.1) | [1.1, 1.5) | [1.5, inf) |
|---|---|---|---|---|---|---|---|
| 300,000 | Poisson | 0.00 / 0.00 (158) | 0.00 / 0.00 (96) | 0.02 / 0.01 (224) | 0.67 / 0.43 (24) | 0.90 / 0.72 (138) | 1.00 / 0.99 (80) |
| 300,000 | Copilot | 0.00 / 0.00 (27) | 0.00 / 0.00 (97) | 0.01 / 0.00 (98) | 0.19 / 0.12 (95) | 0.79 / 0.58 (149) | 1.00 / 0.92 (254) |
| 300,000 | Azure code | 0.00 / 0.00 (2) | 0.00 / 0.00 (43) | 0.02 / 0.00 (62) | 0.05 / 0.02 (74) | 0.64 / 0.27 (142) | 1.00 / 0.72 (397) |
| 300,000 | Azure conv | 0.00 / 0.00 (75) | 0.00 / 0.00 (105) | 0.00 / 0.00 (102) | 0.10 / 0.05 (164) | 0.70 / 0.47 (94) | 1.00 / 0.88 (180) |
| 300,000 | BurstGPT | | | 0.20 / 0.03 (10) | 0.29 / 0.03 (24) | 0.78 / 0.20 (63) | 1.00 / 0.71 (623) |
| 955,757 | Poisson | 0.00 / 0.00 (427) | 0.00 / 0.00 (213) | 0.00 / 0.00 (80) | | | |
| 955,757 | Copilot | 0.00 / 0.00 (265) | 0.00 / 0.00 (145) | 0.05 / 0.05 (131) | 0.41 / 0.29 (83) | 1.00 / 0.86 (80) | 1.00 / 1.00 (16) |
| 955,757 | Azure code | 0.00 / 0.00 (175) | 0.00 / 0.00 (119) | 0.00 / 0.00 (101) | 0.34 / 0.13 (92) | 0.97 / 0.55 (144) | 1.00 / 0.62 (89) |
| 955,757 | Azure conv | 0.00 / 0.00 (325) | 0.00 / 0.00 (181) | 0.00 / 0.00 (117) | 0.14 / 0.09 (91) | 1.00 / 0.83 (6) | |
| 955,757 | BurstGPT | 0.06 / 0.01 (78) | 0.05 / 0.00 (62) | 0.39 / 0.13 (44) | 0.59 / 0.26 (54) | 0.99 / 0.60 (104) | 1.00 / 0.76 (378) |

Reading by the plan's rule (P(any trap) = 0 in a bin with at least 50 runs): on the Copilot and both Azure traces, and under
Poisson, no run whose peak hour was below 0.7 of the warm-cache capacity entered the trap, at both pools where the bins hold 50 or
more runs (Azure code at 300,000: the bins below 0.7 hold 45 runs in all, below the rule's 50). Between 0.7 and 0.9 the share is
0.00 to 0.05; from 0.9 to 1.1 it is 0.05 to 0.67; above 1.1 it is 0.64 to 1.00. The exception is BurstGPT at 955,757, where 6% and
5% of days with peak-hour utilisation below 0.5 and in [0.5, 0.7) entered the trap; those are thin days whose load sits in a few
non-empty hours (assumption g: the 1-h peak understates their sub-hour peaks), and the >= 50k sub-row shows no trap at 0.6x to 1.0x.
The paper concedes this: in this model the trap appeared on days whose peak hour approached or exceeded the warm-cache capacity,
and an operator who sizes the peak hour below about 0.7 of it did not see it (except on BurstGPT's thin days). At the 30% headroom
level the peak hour of the Copilot day is 2.36x (P50, 300,000; 1.18 of `C_on`) and 7.57x (955,757; 1.16 of `C_on`): sizing the
mean by the warm-cache capacity puts the daily peak above it.

## The sentence the paper may print

"In a model study (the calibrated simulator, not an engine), session arrivals that follow the daily shape of the public GitHub
Copilot agent-session trace at a mean load of 1.40 times the all-miss rate, which is 70% of the simulator's warm-cache capacity at
the 300,000-token pool, left the simulated engine trapped for 46% of the day (95% interval 31% to 62%, 80 runs over 16 day
offsets; 61% of runs trapped at least once), against 0% for Poisson arrivals at the same mean; smoothing the trace to hourly
rates reproduces this, so the daily peak, which exceeds the warm-cache capacity, drives it, and the session cap of 20 removed every
trapped window (0 of 12,735 capped runs over four traces and both pools) at a median wait to admission of 1 s on this trace."

Sources of each number:

| number | source |
|---|---|
| 1.40x = 70% of `C_on` (2.0x, from-empty edge) | `PLAN_REGIME.md` Sec. 3; `SIMULATOR_NOTE.md` Sec. 2; `TABLES.md` R0 |
| 46% [31%, 62%], n = 80 (16 offsets x 5 seeds), 61% any trap | `TABLES.md` R1 pool 300,000, level 1.4, Copilot; `cells.csv` (primary, copilot, 300000, 1.4, 0) |
| 0% Poisson | `TABLES.md` R1 pool 300,000, level 1.4, Poisson (mean 0.00 [0.00, 0.00]; 1 of 80 runs had one trapped window, P(any) 0.01) |
| hourly reproduces | `TABLES.md` R4, 300,000, 1.4, Copilot, hourly: -0.02 [-0.26, 0.21], "reproduces primary" |
| daily peak above `C_on` | `TABLES.md` R1 peak-hour rate P50 2.36x (= 1.18 of 2.0x) |
| 0 of 12,735 capped runs | `runs.csv`: status done, cap 1, any_trap all 0 |
| median wait 1 s | `TABLES.md` R2 cap 20, 300,000, 1.4, Copilot: wait P50 1 s (P10-P90 0-195) |
| arm, manifest | primary arm, no cap / cap 20, manifest commit `69e2f25b`, config `production` |

Wording note: the Poisson mean is 0.00 to two decimals but 1 of its 80 runs had a trapped window; write "0%" or "0.00", never
"no run". At the engine's own pool the
same reading is 70% [52%, 86%] at 4.55x (Copilot), Poisson 0.00, hourly reproduces, cap 64 wait P50 48 s.

## What the paper must not say

- That real deployments sit (or do not sit) in the bistable region, or any probability of the trap "in production".
- Anything about an engine from these runs; the numbers are the calibrated simulator's (whose from-empty edge at 955,757 is higher
  than the engine's and whose blind predictions missed three times, App. G). Never "the calibrated model" (that is model K).
- That one trace stands for a class of services ("coding agents trap", "chat services do not").
- That an episode is "permanent": it is "not ended within the simulated day".
- That the cap is free: it costs waits of up to hours at the higher levels and on bursty traces, and above `mu(20)` at 300,000 the
  gate queue grows through the day.
- That minute-scale bursts cause the trap on the Copilot trace: the hourly arm reproduces it (the daily cycle drives it).
- That BurstGPT's low-level traps are realistic burstiness: they come from thin days with long empty stretches (assumption g);
  the >= 50k sub-row is the one to quote.
- Any direction for cells read "inconclusive at this n" (e.g. Copilot at 1.0x / 300,000, at 3.0x and 3.25x / 955,757).
- That an operator who sizes by the peak hour is at risk: R5 shows no trap below 0.7 peak-hour utilisation on Copilot and Azure.
- Request traces (Azure, BurstGPT) as session arrivals without saying they stand in for them (assumption b).
- Words "confirmed", "validated", "preregistered".

## Departures from the plan and notes (all dated 2026-11-30)

- 2026-11-30: none of the 25,920 planned runs failed; no level was dropped. 450 thinned runs (Copilot; 225 no cap, 225 cap) are
  infeasible as the plan specifies (p > 1): 20, 25, 25 at 2.0, 2.5, 3.0x / 300,000 and 20, 25, 25, 25, 30, 30 at 1.95 to 4.55x /
  955,757, per cap setting.
- 2026-11-30: the header line of `TABLES.md` reads "done 26190, infeasible 450": `tabulate.py` sums `n_done` over cells and so
  counts the 720 runs of the fixed BurstGPT >= 50k sub-row twice (they are also in the BurstGPT row). The true count is 25,470 done
  + 450 infeasible = 25,920. `tabulate.py` was not changed (it is part of the committed plan); the cell numbers are not affected.
- 2026-11-30: two scripts not named in the plan were added: `scripts/fig_regime.py` (the figure) and `scripts/compact_tables.py`
  (a re-layout of `cells.csv` for this file). Neither computes a new statistic. Not committed.
- 2026-11-30: the branch head moved from `69e2f25b` to `fb2b0ba3` during the run (four paper-text commits); `git diff 69e2f25b
  fb2b0ba3 -- src configs paper_icml/v4/analysis_2026-11-30/regime` is empty, so the inputs equal the manifest's.
- 2026-11-30: nothing was committed; `runs/production/out/` is git-ignored; `runs/production/manifest.json`, `progress.log`,
  `run_stdout.log`, `results/production/`, `fig/` and the two scripts are untracked.

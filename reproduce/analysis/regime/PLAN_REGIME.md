# Operating-regime study: plan (fixed 2026-11-30, before any production run)

**What this is.** A MODEL study. The project's calibrated simulator (`src/prefixmeta`, unchanged; configs
`configs/r6_predict.yaml` for the 300,000-token pool and `configs/r8_native_predict.yaml` for the engine's own pool of
955,757 tokens; policy `fcfs_lru`, batching `mixed`) is driven by session arrivals whose time-varying intensity follows public
LLM-serving arrival traces, at provisioning levels an operator might choose. It is not an engine test. Every table, sentence and
caption it produces says "calibrated simulator" (not "the calibrated model", which in the paper is model K) and "model study".

**Question.** At realistic arrival burstiness and realistic provisioning, how often does the calibrated simulator enter the
trap (the cold-cache state that the paper's burst tests produce), for how long, and does it leave by itself? How much of that is
due to the arrival shape rather than the mean load (difference against Poisson arrivals at the same mean)? What does the paper's
cap cost there? There is no pass mark: the study describes; Sec. 8 fixes what the paper may say for each kind of outcome.

Files: `scripts/regime_lib.py` (every definition below), `scripts/run_regime.py` (manifest, resumable runner, known-answer
tests, segment listing), `scripts/tabulate.py` (tables), `scripts/drive.py` (the driver; see `SIMULATOR_NOTE.md`),
`configs/smoke.json`, `configs/production.json`. Per-run outputs `runs/<name>/out/<run_id>.json.gz` (not in git); manifest
`runs/<name>/manifest.json`; tables `results/<name>/{TABLES.md,cells.csv,runs.csv}`.

## 1. Traces used, and why these

| key | derived file (10-s counts) | what the arrivals are | span used | role |
|---|---|---|---|---|
| `copilot` | `derived/copilot_sessions.csv` | GitHub Copilot coding-agent session starts (Azure Public Dataset, CC BY 4.0; Liu et al., arXiv 2608.00101) | 5 days, 2026-06-03 to 06-07 UTC (Wed to Sun) | primary: the only production-scale trace of agent-session arrivals |
| `azure24_code` | `derived/azure24_code.csv` | requests of a code service (Azure LLM inference 2024; DynamoLLM, HPCA 2025) | 7 days | strong daily cycle (peak hour 2.16x, trough 0.24x of the mean) |
| `azure24_conv` | `derived/azure24_conv.csv` | requests of a conversation service (same release) | 7 days | smooth (no 1-min rate above 2x the mean) |
| `burstgpt` | `derived/burstgpt_12_all.csv` | requests, mostly API (BurstGPT files 1+2; Wang et al., KDD 2025) | 121 days | heavy-tailed contrast (1-h peak/mean 18) |

Not used: Azure 2023, Mooncake, Qwen-Bailian (1 to 2 h: shorter than one run), Azure multimodal (not LLM text serving),
FreeInference (0.0009 session starts/s: too thin to define an intensity), BurstGPT file 3 (same service as files 1+2), ServeGen
and the LMCache traces (no arrival times). SHA-256 of the four derived files (and of the scripts and simulator configs) are
written into the manifest; `derived/RAW_SHA256.txt` holds those of the raw downloads.

## 2. Arrival process

- **Intensity.** For trace `x` with 10-s counts `c_i`: `x_i` = centred moving average of `c_i` over `k` bins, chosen per
  (trace, offset) from that run's scored day: `k` is the smallest odd number with `k * m_day >= 100`, `m_day` the mean count
  per 10-s bin of the scored day. The trace's own counting noise is then at most 10% of the intensity at the scored day's mean
  (`1/sqrt(k * m_day)`); it is larger in the day's quieter hours and smaller in its busier ones. `k` and this noise are stored
  per offset in the manifest (`segments`) and shown in R0 with the scored day's arrival count and its share of empty 10-s
  bins. A whole-trace `k` (as in the first draft of this plan) would leave noise of 0.12 to 0.19 on the Copilot days from
  Friday on (o10 to o15) and 0.13 to 0.47 on 12 of the 16 BurstGPT days, where counting noise would become intensity shape.
  With the per-day rule `k` is 1 (10 s) for both Azure traces, 150 to 230 s on Copilot o00 to o09, 370 to 890 s on o10 to o15,
  70 s on the four busy BurstGPT days (o10, o12 to o14) and 370 to 4,610 s on the other twelve; on the four thinnest BurstGPT
  days (o00, o01, o04, o05: 1,875 to 3,412 arrivals) `k` is 2,550 to 4,610 s, as long as or longer than the hourly arm's
  3,610 s, so there the primary arm carries the daily shape only. Known-answer test KAT2b checks the rule on all 64 scored days.
- **Run segment.** A run covers trace time `[o, o + 90,000 s)`: a warm-up hour `[o, o + 3,600)` simulated from empty and not
  scored, then one scored simulated day. Offsets `o_j = j * stride`, `j = 0..15`: stride 6 h (`copilot`, covering hours 0 to 115
  of 120, Wed to Sun), 9 h (both Azure traces, hours 0 to 160 of 168), 6 d 3 h (`burstgpt`: start time of day moves 3 h and the
  weekday moves one day per offset, days 0 to 92 of 121). Offsets overlap in time for `copilot` and the Azure traces.
- **Scaling (primary arm).** Rate `r(t) = s * x_i / 10` on bin `i`, with `s` chosen so that the mean of `r` over the scored day
  equals `level * lambda_miss(pool)` exactly (known-answer test KAT2); the warm-up uses the same `s`. A level is therefore the
  mean load of the simulated day; the trace supplies the shape within that day.
- **Sessions.** A non-homogeneous Poisson process with rate `r(t)` by thinning (`drive.run(pieces=...)`, 10-s pieces); turn
  counts, tool times, prompt and decode lengths are the paper's standard workload, independent of time.
- **Seeds.** Trace arms: seed `100000 + 1000 j + s`, `s = 0..4`. Poisson control: seeds `0..79`.

**Arms** (all at the same levels, pools and cap settings, 80 runs per cell):

| arm | traces | what changes | why |
|---|---|---|---|
| `primary` | all four | as above | the study |
| `poisson` | none | constant rate `level * lambda_miss` (the paper's setting) | control: the effect of real burstiness is primary minus this |
| `thinned` | `copilot` | arrivals are the raw 10-s counts thinned binomially with `p = level * lambda_miss * 86,400 / (arrivals in the scored day)`, placed uniformly in their bin; no smoothing | keeps the trace's own short-scale clustering (diluted by `p`) instead of smoothing it, i.e. this engine serves a random share of the same users. A run with `p > 1` (weekend days at high levels) is recorded as infeasible, not run; R4 compares it with the primary runs of the same offset and seed only |
| `hourly` | `copilot`, `burstgpt` | 3,610-s moving average instead of `k` | daily shape only: splits the effect into the daily cycle and minute-scale bursts |
| `global` | `copilot` | primary intensity (same per-day `k`), `s` set so that the whole 5-day trace's mean count equals the level | keeps weekday and weekend level differences (the level is then the 5-day mean, not the day's) |

Time compression is not used: it would change the ratio between the trace's burst durations and the engine's time scales (a
session lasts minutes) by an arbitrary factor. Request arrivals of a chat or code service stand in for agent-session arrivals in
`azure24_*` and `burstgpt`; only `copilot` records sessions.

## 3. Provisioning levels

Multiples of the calibrated simulator's all-miss rate `lambda_miss` = 0.072187 sessions/s (300,000 tokens) and 0.072037
(955,757; 3-seed means, `SIMULATOR_NOTE.md` Sec. 2); these are 1.009x and 1.003x the engine's `lambda_ref`. The measurements of
`SIMULATOR_NOTE.md` (edge and peak, `scripts/measure_note.py` via `drive.LAMBDA_MISS_SIM`) used the rounded 0.07204 at
955,757 (relative difference 4e-5); `drive.py` keeps that value so that the note's files reproduce, and the study's runs and
tables use `regime_lib.LAMBDA_MISS` only. Cache-on capacity `C_on`: the from-empty edge of the
calibrated simulator (highest multiple with 10 of 10 runs good over 3,000 s; `SIMULATOR_NOTE.md` Sec. 2): 2.0x at 300,000,
6.5x at 955,757. The closed-loop peak (3.13x; 7.45x) is reported as a second, optimistic utilisation column.

| pool | levels (x `lambda_miss`) | utilisation of `C_on` (edge) |
|---|---|---|
| 300,000 | 0.6, 0.8, 1.0, 1.25, 1.4, 1.5, 2.0, 2.5, 3.0 | 0.30, 0.40, 0.50, 0.63, 0.70, 0.75, 1.00, 1.25, 1.50 |
| 955,757 | 0.6, 1.0, 1.5, 1.95, 2.5, 3.0, 3.25, 4.0, 4.55 | 0.09, 0.15, 0.23, 0.30, 0.38, 0.46, 0.50, 0.62, 0.70 |

A headroom rule "mean load = (1 - h) x `C_on`" gives, for h = 30%, 50%, 70%: 1.40x, 1.00x, 0.60x at 300,000 and 4.55x, 3.25x,
1.95x at 955,757 (all in the grid). With the closed peak as `C_on`: 2.19x, 1.57x, 0.94x and 5.22x, 3.73x, 2.24x. An operator who
sizes by the warm-cache capacity with 30% headroom is at 1.40x (300,000) or 4.55x (955,757) the all-miss rate, inside the band
where the paper's burst tests trap the engine. Table R5 re-reads the same runs by peak-hour load, for an operator who sizes the
peak hour rather than the mean.

## 4. Cap arm

Every cell is run without a cap and with the engine tests' cap (static FIFO session gate from t = 0): 20 sessions at 300,000,
64 at 955,757 (`SIMULATOR_NOTE.md` Sec. 5). In the simulator's closed curve `mu(20)` is 0.183 to 0.226 sessions/s
(2.5x to 3.1x) and `mu(64)` = 0.512 (7.1x), so at 300,000 the levels 2.5 and 3.0 can exceed what the cap carries.

## 5. Reported quantities (per run; the unit is one offset-and-seed run, 80 per cell)

Windows of 100 s; state per window by `drive.score_windows`: **trapped** if the follow-up hit fraction over the trailing
3,000 s is below 0.2 (the paper's stuck rule), else **good** if over the trailing 300 s more than 80% of turns hit and the mean
backlog (waiting + gate) is under 20, else between. Over the scored day (864 windows; times from its start):

1. **time to the first trapped window** (end of that window; censored at 24 h);
2. **fraction of time trapped** (trapped windows / 864);
3. **entries into the trap per simulated day** (maximal runs of trapped windows that start in the scored day; one trapped at
   the start that began in the warm-up is counted as inherited, not as an entry); and **whether each episode ends by itself**
   within the run (it can end in no other way: there is no operator in the simulator), with the arrival rate over the 3,000 s
   before each entry and before each exit, as multiples of `lambda_miss`;
4. **follow-up hit fraction** of the scored day (follow-up hits / follow-ups, by admission time);
5. with the cap: **wait to first admission** (session arrival to the admission of its turn 1: gate plus engine queue; mean over
   sessions admitted in the day, and the P95 of the 100-s window means), **completed sessions per hour**, and the sessions still
   in the system at the end (their wait is not in the mean);
6. also: completed sessions and arrivals per hour (both arms), the peak 1-h arrival rate of the day (x `lambda_miss`).

Per cell: mean with a 95% bootstrap interval (2,000 resamples, seed 20261130; whole offsets resampled for trace arms, runs for
Poisson), P10/P50/P90 over runs, P(any trapped window). Because offsets overlap and come from one deployment per trace, the
intervals describe this design, not a population of deployments. Sensitivity of the trailing span: the same runs re-scored with
a 1,000-s stuck span (from the stored per-window counts; no new runs).

## 6. Tables (`results/production/TABLES.md`, written by `tabulate.py`; layout as in `results/smoke/TABLES.md`)

- **R0** levels: multiple, x engine `lambda_ref`, utilisation of `C_on` (edge, peak); the headroom mapping.
- **R0** also lists every scored day (trace, offset): arrivals, mean relative to the trace mean, `k`, counting noise at the
  day's mean, share of empty 10-s bins.
- **R1** (one per pool, no cap): rows level x source (Poisson, then the four traces; primary arm; then a fixed BurstGPT
  sub-row restricted to the offsets whose scored day has at least 50,000 arrivals, also in R2 and R3). Columns: n done/planned;
  P(any trap) [95%]; first trap P50 (P10-P90) h; fraction trapped mean [95%] (P10-P90); entries/day mean (P90); episodes ended
  in run / all and P50 rate before exit; follow-up hit P50 (P10-P90); done/h; arrivals/h; peak-hour rate.
- **R2** (one per pool, cap): P(any trap); fraction trapped; wait to first admission P50 (P10-P90); P95 window wait; done/h with
  and without the cap; in system at end.
- **R3** real shape minus Poisson: delta P(any trap) and delta fraction trapped [95%], no cap; delta fraction trapped, cap;
  each delta fraction with its reading by the fixed rule of Sec. 8.
- **R4** sensitivity arms against the primary arm of the same trace (no cap), with the Sec. 8 reading, and the 1,000-s span
  re-scoring. Thinned against primary is paired: per-run differences on the same (offset, seed), bootstrap over offsets.
  Hourly and global against primary: unpaired bootstrap over offsets.
- **R5** primary and Poisson, no cap, pooled over levels and binned by peak-hour utilisation (peak 1-h rate / `C_on` edge) in
  fixed bins [0, 0.5), [0.5, 0.7), [0.7, 0.9), [0.9, 1.1), [1.1, 1.5), [1.5, inf).

## 7. Size, commands, checks

Production: 5 arms, 25,920 runs (primary 11,520; Poisson 2,880; thinned 2,880; hourly 5,760; global 2,880) = 2 pools x 9
levels x 2 cap settings x 80 runs per source. Smoke speed on this PC: mean 3.1 s per 25-h run, 80 runs in 0.8 min with 5
processes; production estimate 4 to 5 h with 5 processes (half of the 10 cores), up to about 10 h if the PC is loaded.
Storage about 12 KB per run (about 300 MB, `runs/*/out/` is git-ignored; the manifest and the tables are the record).

```
cd <work tree>; PY=".venvs/nova-research/Scripts/python.exe"; export PYTHONPATH="src;."
$PY paper_icml/v4/analysis_2026-11-30/regime/scripts/run_regime.py kat                       # study-layer known answers
$PY paper_icml/v4/analysis_2026-11-30/regime/scripts/drive.py kat                            # driver known answers
$PY paper_icml/v4/analysis_2026-11-30/regime/scripts/run_regime.py manifest production.json
$PY paper_icml/v4/analysis_2026-11-30/regime/scripts/run_regime.py run production.json --workers 5   # resumable
$PY paper_icml/v4/analysis_2026-11-30/regime/scripts/tabulate.py production
```

`run` refuses if the config, a derived trace file, a script or a simulator config differs from its manifest; a missing output
is rerun on the next `run`; errors are logged in `runs/<name>/progress.log` and reported in the tables as n done < n planned.

Checks done before production (2026-11-30): `drive.py kat` all pass, identical to the scout's output (`derived/kat_drive_rerun.txt`);
`run_regime.py kat` all pass (`derived/kat_regime.txt`): KAT1 a flat trace through the scaling path gives series identical to the
Poisson control (no cap; and cap 20 at 2.5x); KAT2 the scored-day mean equals the level to about 4e-16 on every trace, both arms;
KAT2b the per-day smoothing rule holds on all 64 scored days and the segment smoothing equals the whole-trace moving average;
KAT3 the thinned arm keeps the right number of arrivals (200 seeds); KAT4 the metrics on a hand-made state string;
KAT5 the stored series reproduce the driver's states; KAT6 the driver's thinning against a non-constant intensity (a
sinusoid with a 200-s spike and a 2,000-s zero stretch, 400 seeds): realised counts per 500-s block against the integral of
the rate (chi-square), variance/mean per block, no arrival in the zero stretch, the spike's count, and turn counts independent
of the rate. `load_counts` checks each derived file's row count and count sum against its `meta.json`. Smoke (`configs/smoke.json`, 80 runs, offset 0, one seed, all arms):
`results/smoke/TABLES.md`. The smoke numbers are not results and are not cited.

## 8. Assumptions, limits, and what the paper may say

Assumptions, stated wherever a number is used: (a) the calibrated simulator is a model of one engine cell, not an engine; its
from-empty edge at the engine's own pool is higher than the engine's, and its blind predictions missed three times (App. G);
(b) request arrivals of a chat, code or API service stand in for agent-session arrivals (except `copilot`); (c) each trace is one
deployment over days, not the world; (d) one engine instance, no autoscaling, shedding, retries or abandonment; arrivals do not
react to the engine; (e) only the arrival rate follows the trace; the session law is the paper's standard workload; (f) the
3,000-s stuck rule labels a collapse up to 3,000 s late (the 1,000-s re-scoring bounds this); (g) BurstGPT scored days include
empty stretches of up to several hours (longest run of empty 10-s bins 0.8 to 2.5 h on 11 of 16 offsets; 0.3 h on the busy
o12 to o14) and 22% to 84% of their 10-s bins are empty; 12 of the 16 days have 1,875 to 24,540 requests; whether those stretches are idle time or gaps in logging is unknown, and
scaling such a day to the level puts its whole load into its non-empty hours (schedule peaks many times the level). The trace's
shape is used as published; R0 gives each day's arrival count and empty-bin share, and R1 to R3 carry a fixed BurstGPT sub-row
restricted to the offsets whose scored day has at least 50,000 arrivals; (h) the trace's counting noise at the day's mean is
at most 10% (Sec. 2) but larger in quiet hours, so a small part of the primary arm's minute-scale shape is sampling noise of
the trace, not real burstiness.

**Outcome rules (fixed before the production manifest; applied by `tabulate.py`, column 'reading' of R3 and R4).** For a
difference `delta` (real shape minus Poisson in R3; arm minus primary in R4) of the fraction of time trapped, with its 95%
bootstrap interval [lo, hi], at one level, pool and cap setting:

- **adds**: lo > 0;
- **removes**: hi < 0;
- **no different**: lo <= 0 <= hi and |delta| < 0.05;
- **inconclusive at this n**: every other case (the interval contains 0 and |delta| >= 0.05).

The hourly arm **reproduces** the primary arm when the 95% interval of delta(hourly - primary, fraction trapped) contains 0
and |delta| < 0.05; otherwise the remainder is attributed to minute-scale shape, which includes the trace's residual counting
noise (assumption h). Delta P(any trap) is reported beside it and read by the same thresholds, but the reading in the tables
and in the paper is that of the fraction trapped. No other reading is used.

What the paper may say, by outcome (statements are about the calibrated simulator under these traces' arrival shapes):

- **No different** at a level: it says so: at that load, these arrival shapes neither add nor remove trapped time against
  Poisson arrivals at the same mean; the risk is set by the mean load relative to the all-miss rate.
- **Adds** at levels below `C_on` (in particular at the headroom levels): it reports the fraction trapped, P(any trap) and
  the Poisson value at that level, with n and the interval, as "in the calibrated simulator, an engine sized at U of its
  warm-cache capacity on the X arrival shape". It names the driver from R4 by the rule above: if the hourly arm reproduces the
  primary arm, the daily cycle drives it (a peak-hour sizing or an autoscaler acting on hours would remove it, and the paper
  says that); if not, the remainder is minute-scale shape (bursts plus residual trace noise), and the paper says it that way.
- **Removes** (e.g. troughs drain the trap where Poisson stays above the all-miss rate): it says so.
- **Inconclusive at this n**: it reports the numbers with the interval and says the difference is not resolved at this n; it
  draws no direction from it.
- **No trap below a peak-hour utilisation** (R5: P(any trap) = 0 in a bin with at least 50 runs): it says that in this model
  the trap appeared only on days whose peak hour exceeded the warm-cache capacity, and that an operator who sizes the peak hour
  below it did not see it. This concedes the reviewer's point to that extent, and the paper writes it that way.
- **Exits**: it reports how many episodes ended within the day and the arrival rate before the exit (expected below 1x); an
  episode that did not end is "not ended within the simulated day", never "permanent".
- **Cap**: it reports the trapped time with and without the cap and the wait and throughput the cap costs, including levels
  where the gate queue grows through the day (in system at end).

The paper may not say: that real deployments sit (or do not sit) in the bistable region; a probability of the trap "in
production"; anything about an engine from these runs; that one trace stands for a class of services; any reading the tables do
not show at the stated n. Every number cited carries the arm, trace, pool, level, cap, n and the manifest's commit.

Changes after the production manifest is written are made only as a new config name with a dated note appended here.

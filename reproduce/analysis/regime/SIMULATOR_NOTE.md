# The simulator for the operating-regime study

Written 2026-11-30 for the people who plan and run the regime study. This study is a **model study**: the project's calibrated
simulator, driven by session arrivals whose time-varying intensity follows public LLM-serving arrival traces. It is not an engine
test, and every table and sentence it produces must say so. This note reads the code and the paper's sources at `icml/cut8`
(head `bbf49506`). All numbers it adds come from short runs on this PC, made by `scripts/measure_note.py` (outputs in
`derived/note_*.json`) and by `scripts/drive.py kat` (`derived/kat_drive.txt`). Nothing in `src/` was changed.

## 0. Three models, one name to avoid

The paper's sources use three simulation layers. Keep them apart in every text.

| layer | what it is | where the paper uses it | code |
|---|---|---|---|
| **the simulator** (calibrated, iteration-level) | an iteration-level model of a continuous-batching engine with a prefix cache, KV pool `M` tokens, chunked prefill, FCFS admission, LRU eviction of whole idle sessions; per-iteration costs from a fit to SGLang server logs | the simulator's predictions fixed before the engine tests (App. G: "3 simulator predictions missed", "primary call from the simulator on the exact plans", rescue release times) | `src/prefixmeta/` (`engine.py`, `sim.py`, `workload.py`, `gate_control.py`) |
| **the calibrated model** (model K) | the paper's queueing model, one unit-rate processor-sharing server, costs `c_k = a + b u_k` fitted to `lambda_ref` and `mu_max` | App. J (cap simulations, "gated simulator"), App. C.1 (`appC1:proxy`), App. D (`SIM`) | `paper_icml/theory_r5_2026-11-27/sim_t3/modelk_gate.py` with `std_params.py` |
| **model F** (fluid) | cache-free fluid of a trapped engine; every turn misses, one FCFS server | App. E (cut and deep-cut tests) | `analysis/theory/icml/cut_predict.py`; `v4/analysis_2026-11-27/recover_drain/`; `n_b` in `analysis/theory/merged/extras.py` |

The paper calls model K "the calibrated model". This study drives **the simulator** (`src/prefixmeta`), the only layer with a
cache, an engine-like batch and a pool. Write "the calibrated simulator", never "the calibrated model", for it.

## 1. Which configuration stands for which engine cell

| engine cell | simulator configuration | pool | where its constants come from |
|---|---|---|---|
| headline cell: Qwen2.5-7B-Instruct, SGLang 0.5.22 FCFS, one A100 80GB PCIe, **300,000-token pool** | `configs/r6_predict.yaml` (base chain `configs/prefix_meta_r5.yaml` -> `configs/prefix_meta.yaml`); policy `fcfs_lru`; batching `mixed` (primary) | `kv_memory_tokens: 300000` | engine block copied verbatim from `calibration/round6_server_log_fit/calibration.yaml` (a fit of iteration costs to SGLang server logs: `iter_fixed_s 0.00924`, `iter_floor_s 0.00126`, `per_token_s 6.26e-05`, `decode_attn_s 0.00031`, `prefill_attn_s 2.24e-09`, chunk 8,192, 256 running sequences); `full_reserve`; finished-session KV freed at once |
| the engine's own pool, **955,757 tokens** (same model, engine, GPU) | `configs/r8_native_predict.yaml` (same base chain, same policy and batching) | `kv_memory_tokens: 955757` | the same engine block with one edit, the pool (SGLang's `max_total_num_tokens` with no KV cap). `configs/r7_robustness.yaml` carries the same engine at 300k |

Workload in both: first prompt 2,000 tokens, +550 new tokens a turn, 100 decoded tokens, `T = min(Geometric(1/15), 60)`
(`E[T] = 14.761`), tool times Exp(5 s), no shared prefix. This is the paper's standard workload (sec2.tex, appK.tex).
`batching: separate_prefill_priority` is the secondary mode of every prediction (`--set engine.batching=...`; `drive.run(..., batching=...)`).
The cell files `analysis/theory/cells/a100_300k.yaml` and `a100_native.yaml` record the engine's `lambda_ref`, the test rates
(1.35, 1.65 at 300k; 2.5, 4.0 at the own pool) and the caps (20, 64).

**The calibrated model (model K) used by App. J** (for reference): `std_params.py`: `lambda_ref = 0.071534`, `mu_max = 0.233332`
sessions/s (the closed-loop maximum), `E_max = 40,450` tokens, `a = 0.24693 s`, `b = 66.877 us/token`, pools 300,000, 600,000,
955,757 (appC_1.tex `appC1:proxy`). Model K's miss cost does not depend on the pool, so its all-miss rate is `lambda_ref` at every pool.

**Scripts behind the paper's simulation tables.**
- App. J, Sec. J.1 (176 runs, caps n = 9 at 600k and n = 12 at 955,757; Table `appJ:tab-caps`): `paper_icml/theory_r4_2026-11-26/sim_caps/`
  (`run_caps.py`, `modelk_gate.py`, `std_params.py`, `summarize_caps.py` -> `TABLES_CAPS.md`, `results_caps.jsonl`, `REPORT.md`; the
  closed-network formula in `formula_check.py`).
- App. J, Sec. J.2 (2,976 runs at three pools; Tables `appJ:tab-t3`, `appJ:tab-t3caps`): `paper_icml/theory_r5_2026-11-27/sim_t3/`
  (`run_t3.py` variants main, noburst, b800, b2000t0, fcfs1, long, overcap; `summarize_t3.py` -> `TABLES_T3.md`, `TABLES_T3_SUPP.md`;
  `closing_numbers_t3.py`; `self_check_gate.py`, `sat_check.py`). The 80-run spontaneous-tipping check with two simulators is
  `paper_icml/theory_r3_2026-11-26/sim_check/spont_tip.txt` (cited in `closing_text_t3.md`).
- App. E (model F): constants and the drain analysis in `v4/analysis_2026-11-27/recover_drain/` (`run_manifest.json`, `DEFINITION.md`,
  `TABLES.md`); the cut test's per-seed predictions from `analysis/theory/icml/cut_predict.py` (registrations
  `configs/agentload_prereg_2026-11-05_cut_{a115,b085}.yaml`).
- The simulator's own predictions (App. G) come from `src/prefixmeta/r6_predict.py` (`notes/PREDICTIONS.md`), `r8_native_report.py`
  (`notes/PREDICTIONS_native.md`) and the round-11 drivers `experiments/r11_predict_{basin,rescue,lpminf}.py`.

## 2. All-miss rate and cache-on capacity

Rates are in sessions per second. The engine's `lambda_ref` is the rate of the engine's cache-off calibration; the simulator has its own.

| quantity | 300,000 tokens | 955,757 tokens | how obtained |
|---|---|---|---|
| engine `lambda_ref` (cache off, closed POP 32, turns-based) | 0.071534 | 0.0717974 | paper sec2/appK; cell files `a100_300k.yaml`, `a100_native.yaml` |
| **simulator all-miss rate** (cache off, closed POP 32, window [900, 2700) s, turns / s / 14.761, 3 seeds, mixed) | **0.072187** (seeds 0.07275, 0.07008, 0.07373) | **0.072037** (0.07264, 0.07053, 0.07294) | `notes/PREDICTIONS.md` B1 and `notes/PREDICTIONS_native.md` B1n; rerun here bit for bit (`derived/note_allmiss.json`) |
| simulator / engine all-miss rate | 1.009 | 1.003 | arithmetic |
| simulator all-miss token rate | 11,220 tok/s | 11,239 tok/s | the two notes |
| **simulator from-empty edge** (cache-on capacity of the good state from empty; 3,000 s, Poisson, the from-empty queue rule: final backlog < 50 and rise over the last 1,500 s <= 10), stable runs of 10, by multiple of the simulator's all-miss rate | x1.5 10, x2.0 10, x2.25 7, x2.5 6, x3.0 1 | x5.0 10, x6.0 10, x6.5 10, x7.0 7, x7.5 2 | short runs here, seeds 0 to 9 (`derived/note_edge.json`); the earlier 20-seed sweep at 300k: all stable to 0.15 sessions/s (2.08x), stable fraction 0.5 at 0.191 (2.65x); at 955,757: edge 6.5x (0.468), 0.5 at 7.2x |
| engine from-empty edge (hit-loss rule, post hoc), multiples of `lambda_ref` | highest good 2.0, lowest loss 2.5 | highest good 5.5, lowest loss 6.5 | appH.tex Table `appH:tab-expedges` |
| simulator closed-loop peak `mu(n)` (cache on, upper bound for any open-loop rate) | 0.226 at n = 24 (3.1x) | 0.537 at n = 72 (7.45x) | `notes/PREDICTIONS.md` B4 (seed 0) and `notes/PREDICTIONS_native.md` B4n (3 seeds) |

**Reading for the study.** The largest rate the good state carries from empty is about **2.0x to 2.25x** the all-miss rate at
300,000 tokens (0.144 to 0.162 sessions/s) and about **6.5x** at 955,757 tokens (0.468 sessions/s); above that the fraction of runs
that lose their hits within 3,000 s rises quickly. Those are from-empty values over 3,000 s; they are not lifetimes, and a run below
them can still tip later (App. J reports 3 of 80 and 5 of 80 spontaneous tips in model K at 1.65x and 300k over 40,000 s). An operator
who provisions "by the cache-on capacity" can be modelled as choosing a mean load `rho_on = mean rate / C_on` with `C_on` the from-empty
edge (or the closed peak as an optimistic bound); the study should state which.

For the paired protocol the driver reproduces the expected calls: at 1.35x and 1.65x (300k) and 2.5x and 4.0x (955,757) of the engine's
`lambda_ref`, seeds 0 to 2, 8,700 s, a burst of 200 in 60 s at 1,200 s: no-burst good 3/3, burst stuck 3/3, capped (20; 64) good 3/3
at each rate (`derived/note_paired_check.txt`). These are simulator seeds, not the engine's plans.

## 3. How to drive the simulator with a time-varying rate (no change to src/)

What exists:
- **Engine load generator** (`src/agentload/workload.py`): `arrivals.kind: ramp` with `ramp` knots `[[t, rate], ...]`, a piecewise-linear rate
  through the knots, made by thinning a Poisson process at the largest knot rate (`ramp_times`; candidates on stream `S_ARRIVALS`, keep
  uniforms on `S_THIN`). The cut tests used it with a step: `ramp: [[0, 1.65], [2400, 1.65], [2400.001, 0.85], [8700, 0.85]]`,
  `ramp_is_mult: true` (`configs/agentload_e2_cut_b085.yaml`), so the arrivals before the cut equal those of the constant 1.65x arm.
- **Simulator** (`src/prefixmeta/workload.py` `ArrivalPlan`): only `constant`, `triangle` (one linear ramp up and down), `closed`, `none`,
  plus a burst, a cold start and a lull (keep probability in one interval). No general schedule.
- **Session injection**: `prefixmeta.sim.simulate(cfg, rs, specs=SessionSpecs(...))` takes the sessions (arrival times, turn counts,
  tool times) as given. The round-11 predictions used it to serve the engine jobs' exact plans
  (`experiments/r11_predict_basin.py`: `agentload.workload.build_open_plan` -> `plan_to_specs` -> `simulate(..., specs=)`).

**The driver** (`scripts/drive.py`) uses the injection route. `drive.run(pool, pieces=[(start_s, rate), ...] | arrival_times=[...],
seed, cap=None, horizon_s, window_s=100, burst=None, batching="mixed")`:
- *pieces*: a piecewise-constant rate (first piece at 0; each holds to the next start; the last to the horizon). A trace binned in 10 s
  bins is a list of 10 s pieces. Arrivals are a non-homogeneous Poisson process by thinning: candidates at `r_max` from the simulator's
  own arrival stream (child 0 of `SeedSequence(seed)`, drawn exactly as the plain simulator draws a constant rate), kept with
  probability `r(t)/r_max` using uniforms from child 4 (the child the lull option uses). Turn counts and tool times are drawn for every
  candidate from children 1 and 2, in arrival order, so schedules with the same seed and `r_max` share their sessions (common random
  numbers; e.g. the same trace shape at several provisioning levels should be scaled so that `r_max` differs, or compared at fixed `r_max`).
- *arrival_times*: arrivals injected as a list (e.g. a trace's own request times, rescaled); turn counts and tool times from children 1 and 2.
- *cap*: static FIFO session gate (Sec. 5). *burst*: `(n, t0, width)` drawn as the plain simulator draws it.
- Known-answer tests (`python scripts/drive.py kat`, all pass, `derived/kat_drive.txt`): a constant schedule, a two-piece schedule with
  equal rates, a constant schedule with a burst of 200 and the paper's cap, and the plain simulator's own arrival times given as a list
  each reproduce the plain simulator at that rate, seed, burst and cap in every window field and every non-timing summary field, at both
  pools; a three-piece schedule run twice is identical. Thinning is unbiased: on a three-piece schedule (1, 0.5, 2 x `lambda_ref`) the mean
  rate per piece was within 2.3 standard errors of the target over 200 seeds (`derived/note_thin.json`) and within 2.2 over 3,000 further
  seeds (1000 to 3999; a console check, z = -0.31, -2.13, 0.13, not saved).
- To reproduce an engine job's plan exactly (rather than the simulator's own streams), build it with `agentload.workload.build_open_plan`
  and pass it through `plan_to_specs` of `experiments/r11_predict_basin.py`; `arrival_times` alone carries only the times.

## 4. How a state is scored good or trapped

Paper rules (sec2.tex, appK.tex; engine tests, 8,700 s runs):
- **stuck** (trapped): the follow-up hit fraction over the last 3,000 s ([5,700, 8,700) s) is below **0.2**. A turn hits if more than half
  its prompt is cached; follow-ups are turns 2 and later.
- **good**: over the last 300 s more than **80%** of turns hit and fewer than **20** requests are outstanding on average.
- **called trapped** (the trap rule's per-run label, stricter): uncached prefill within 15% of the all-miss token rate and a backlog slope
  above `0.5 (lambda - lambda_ref)`.
- The from-empty edge series uses a hit-loss rule (appH: 100 s bins by completion time, valid with >= 20 follow-ups, below 0.2 over a final
  stretch of >= 5 bins).
- App. J (model K) classes a run at its end by "no hit in the last tenth".

In the driver: `drive.score_windows(rows, window_s)` gives each window, on trailing windows ending at its end,
`fu_hit_3000` (follow-up hits / follow-ups over 3,000 s), `hit_300` (hits / admitted turns over 300 s) and `backlog_300` (mean waiting +
gate over 300 s), and `state` = `trapped` if `fu_hit_3000 < 0.2`, else `good` if `hit_300 > 0.8` and `backlog_300 < 20`, else `between`.
`drive.classify_run(rows, window_s)` applies the two rules at the run's end (the paper's per-run call). `stuck_span_s` and `good_span_s`
can be changed as a labelled sensitivity. Differences from the engine scoring, to be stated: the simulator attributes hits by admission
time (the engine by completion time); its windows record waiting requests, not running ones, so "outstanding" is read as waiting + gate
(as in every simulator prediction of the paper); with a 3,000 s trailing span a collapse is labelled `trapped` only up to 3,000 s after
it (at 2.25x to 2.5x and 300k the from-empty collapses were not yet `trapped` at 3,000 s).

## 5. The session cap

- Simulator: `RunSpec.session_cap_override = n` (driver: `cap=n`) is a static FIFO gate: a session enters the engine only while fewer than
  `n` sessions are in the system; the others wait at the gate in arrival order and count in the backlog; a session in the system is never
  paused (`engine.py` `_arrive`, `_enter`, `_release_gate`). This is the engine tests' client cap (`gate.n_cap` in `src/agentload/client.py`).
- Time-varying caps (engage at a time, release when the gate is empty, pause, shedding, AIMD) are in `src/prefixmeta/gate_control.py`
  (`simulate_gate` with `GateControl(mode="rescue" | "aimd" | "static")`); without a controller it equals `simulate`.
- Caps of the paper's engine tests: **20 at 300,000 tokens and 64 at 955,757 tokens** (the capped arm, sec3/appG; the smallest closed-curve
  population within 5% of the throughput peak). Rescue test: cap 20 engaged at 1,800 s (300k), cap 64 at 2,100 s (own pool).
- Caps of the calibrated model (model K, not the simulator): App. C.1 certifies with `n = 9` at 600,000 and `n = 12` at 955,757 tokens;
  at 300,000 no cap certifies a rate above `lambda_ref` (best `n = 7`). App. J simulates `n = floor(M / E_max) - g`, `g = 0, 1, 2`:
  7, 6, 5 at 300,000; 14, 13, 12 at 600,000; 23, 22, 21 at 955,757; and 8 to 20 at 300,000 beyond the slack.
- For the regime study the natural arms are no cap and the engine tests' caps (20; 64). A cap trades throughput: in the simulator's closed
  curve `mu(20)` lies between 0.183 (n = 16) and 0.226 (n = 24) at 300k, and `mu(64) = 0.512` at 955,757 (`notes/PREDICTIONS*.md`).

## 6. Speed and determinism

Single process on this PC (10 cores, Python 3.12.10, NumPy 1.26.4), seed 0, 20,000 s from empty, constant rate at multiples of the
simulator's all-miss rate, wall clock including session building (`derived/note_speed.json`). Other work was running on the PC; read the
numbers as orders of magnitude.

| pool | 1x | 2x | 3x |
|---|---|---|---|
| 300,000 | 673 simulated h per wall min (good throughout) | 422 (good) | 533 (`trapped` in 74% of the windows; backlog 1,775 at the end) |
| 955,757 | 725 (good) | 475 (good) | 344 (good) |

So one simulated day costs about 2 to 4 s of wall time per process; a 4-process pool (the half-core limit leaves room for 5) does about
1,500 to 2,500 simulated hours per wall minute. The decode-run batching makes the cost scale with events, not iterations
(1.2 million iterations in 58,000 steps at 1x, 300k). A run deep in the trap with a large backlog is not slower here, but `stop_backlog_above`
caps runaway queues if needed.

Determinism: all randomness is pre-drawn from `SeedSequence(seed)`; the same call twice gives identical windows, and another seed gives
different windows (`derived/note_det.json`, both pools). The all-miss rates above reproduce the October values bit for bit. Exact bits are
guaranteed on this PC only: earlier work saw tool-time totals differ in the last bits between Nova (Python 3.11) and the PC (3.12), so a
hash frozen here must not be checked on Nova.

## 7. Limits a reader must know

1. **A model, calibrated on one cell.** Iteration costs were fitted to SGLang 0.5.22 server logs for Qwen2.5-7B on one A100 80GB PCIe.
   The round-6 validation said NO on its declared level test (closed-curve throughput at n = 48 over-predicted by 42%: simulated all-miss
   floor 0.070 against the engine's 0.049; plateau within 9%; hit-fraction crossing 32.5 against 32.2). Quantities set by the cache and
   pool geometry (hit crossings, edges in multiples of the all-miss rate) matched better than levels. The engine's own pool edge is lower
   than the simulator's (engine lost hits at 6.5x; simulator 10/10 stable at 6.5x).
2. **Synthetic workload.** Fixed 100-token decodes, 550 new tokens a turn, geometric turn counts, Exp(5 s) tool times, no prefix shared
   between sessions. A trace drives only the session arrival rate; session lengths, tool times and decode lengths stay the standard law,
   independent of time and of each other. Real traces' request mixes, prompt lengths and prefix sharing are not modelled.
3. **Cache model.** Whole-session, all-or-nothing LRU eviction (a radix tree evicts leaf by leaf); each running request reserves its full
   end-of-turn context at admission (`full_reserve`; no preemption or retraction); a finished session's KV is freed at once (an oracle);
   waiting requests do not pin their KV; no LRU refresh on a prefix match; eviction runs per admission within a pass. No host-memory or
   disk cache tier.
4. **One engine instance.** No replicas, routing, autoscaling, load shedding, timeouts, retries or client abandonment; sessions never give
   up; arrivals are open-loop and independent of the engine's state. An operator's autoscaling or rate limiting must be added as an
   explicit schedule or cap; the simulator does not supply it.
5. **No engine noise.** Costs are deterministic functions of the batch; engine runs on another node type differed by 8% in speed across
   seeds (App. G, P2), which the simulator does not have.
6. **Scoring differences.** Hits by admission time, not completion; "outstanding" read as waiting + gate (running requests not recorded);
   the trailing 3,000 s rule lags a collapse by up to 3,000 s. In a deep trap the completed-turn rate is not `lambda_miss * E[T]`
   (the turn mix shifts toward cheap first turns; at 3x and 300k it was 1.79 turns/s against 1.07 at the all-miss rate), so read the trap
   by hit fraction or token rate, not by completed turns.
7. **Prediction record.** The simulator's blind predictions were not all right: three missed in the trace-fitted cell (one in part), and
   the rescue release times missed in 4 of 9 runs by more than 15% (App. G). A simulator result is a model result, never an engine fact.
8. **Rates.** The simulator's all-miss rate is 1.009x (300k) and 1.003x (955,757) the engine's `lambda_ref`; state which reference a
   multiple uses. Provisioning by "cache-on capacity" depends on which capacity is meant (from-empty edge or closed peak, Sec. 2).
9. **Horizons.** From-empty edges are 3,000 s values; spontaneous tipping below the edge over long horizons is rare but not zero in model K
   (App. J), and no lifetime is estimated by this note.

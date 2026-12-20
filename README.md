# Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving

Code, discrete-event simulator, benchmark harness, admission controllers, and figure/table reproduction scripts for the paper:

**Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving**  
Akshat Valse, Mahdi Samani, and Ali Jannesari (Iowa State University)  
Paper: [arXiv:2612.29390](https://arxiv.org/abs/2612.29390) (supersedes and extends the earlier technical report [arXiv:2611.08902](https://arxiv.org/abs/2611.08902), whose archive remains at [AkshatValse/surviving-llm-stampede](https://github.com/AkshatValse/surviving-llm-stampede))

## Overview

Multi-turn LLM agent workloads revisit long conversation prefixes across tool calls, making KV prefix caching essential for low prefill latency and high token throughput. Under sustained load, however, competing sessions evict one another's cached prefixes before the next turn returns (`prefix-cache thrashing`). Our cache-coupled fluid model proves that under greedy work-conserving admission, any sustained arrival rate above the uncached all-miss capacity $\lambda_{\mathrm{miss}}$ drives cache reuse to zero and causes positive backlog drift, whereas gating active concurrency to fit the KV pool (`pool-sized session caps`) preserves warm-cache service speed up to a higher gated capacity without dropping sessions.

Across 321 GPU-hours of live multi-turn experiments on SGLang and vLLM (single-GPU A100 80 GB and A40 48 GB servers, 32 GiB host-DRAM KV-cache offloading via SGLang HiCache, 4-GPU tensor-parallel `Qwen2.5-32B-Instruct`, real `SWE-bench Verified` trajectories, and 4-replica A100 mixed-traffic serving clusters), pool-sized session caps prevent cache-eviction collapse, rescue live servers mid-overload, and eliminate `Queue + Prefill` amplification. On a 48 GB A40, adding 32 GiB host-DRAM KV offloading absorbs a 60-session burst (`20.7x` lower median latency than GPU-only) yet still collapses under a 200-session burst unless paired with a session cap (`23.4x` lower median latency and `4.5x` fewer gated arrivals than GPU-only cap 24). On a 4-replica A100 cluster under targeted burst traffic, pairing load-aware escape routing with per-replica session caps (`EC4`, cap 32) cuts median end-to-end session latency (timed from scheduled arrival, including gate wait) by `6.35x` relative to uncapped escape routing (`283.5 s` to `44.6 s`) and cuts `p95` tail latency by `1.7-1.9x` relative to sticky routing (`1,133 s` vs. `1,923-2,201 s`).

This repository provides:

1. **Analytical and discrete-event models (`src/prefixmeta/`):** Cache-coupled fluid renewal recursion, Perron root backlog drift rates, non-pausing pool-sized session-cap certificates, and discrete-event prefix-cache simulations matching SGLang and vLLM LRU leaf eviction semantics.
2. **Live multi-turn agent load generator and admission controllers (`src/agentload/`):** Open-loop and closed-loop OpenAI-compatible benchmark client supporting synthetic and real coding-agent trajectory replay (`SWE-bench Verified` and `TraceLab`), non-pausing session caps, mid-overload pausing session caps (which park excess active sessions between turns without dropping trajectories), age/turn shedding, sticky + load-aware cluster routing with per-replica caps (`router.py`), and server-side Prometheus `TTFT / Queue / Prefill / TPOT` telemetry polling (`poller.py`).
3. **Cluster harness and configurations (`configs/`, `slurm/`, `runlists/`):** Reproducible configurations and Slurm job drivers across single-GPU A100 80 GB and A40 48 GB servers, 4-GPU tensor-parallel `Qwen2.5-32B-Instruct` (`TP=4`), and 4-replica A100 mixed-traffic serving clusters on `SGLang 0.5.22` and `vLLM 0.30.0`.
4. **Figure and metric reproduction (`reproduce/`, `paper/`):** Processed per-run CSV/JSON summaries, figure-generation scripts (`make_fig_*.py`), server-side `TTFT / TPOT` decomposition (`extract_ttft_tpot.py`), and the unified LaTeX source of the preprint (`paper/preprint.tex`).

## Repository Structure

```text
prefix-cache-thrashing/
|-- src/
|   |-- agentload/          # Async multi-turn load generator, session-cap gates, cluster router, Prometheus poller
|   `-- prefixmeta/         # Discrete-event KV-cache simulator, fluid stability certificates, live engine probes
|-- configs/                # Workload, calibration, policy, SWE-bench/TraceLab CSV replay, and 4-replica fleet configs
|-- slurm/                  # Slurm job scripts for 1xGPU, 4-GPU TP4 32B, and 4-replica mixed-traffic clusters
|-- runlists/               # Multi-seed experiment runlists
|-- scripts/traces/         # Parsers for public mini-SWE-agent (SWE-bench Verified) and SyFI TraceLab traces
|-- calibration/            # Closed-loop capacity and token-rate calibration utilities
|-- experiments/            # Simulator driver scripts across model families and cache pool sizes
|-- analysis/               # Run log parsers and trajectory metric extractors
|-- reproduce/
|   |-- figures/            # Paper figure scripts (make_fig_*.py) and source CSV datasets (data/)
|   `-- analysis/           # Processed multi-seed CSV/JSON summaries (including TTFT/TPOT decomposition)
|-- paper/                  # Unified LaTeX source for arXiv:2612.29390 (preprint.tex)
`-- tests/                  # Unit and end-to-end test suite
```

## Reproduce the paper

Use CPython 3.12 and run commands from the repository root. The shell examples use Bash or Git Bash. On Windows PowerShell, activate the virtual environment with `.venv\Scripts\Activate.ps1` and set `$env:PYTHONPATH = "src"` before the client commands.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -rs
```

The test suite uses temporary localhost mock servers. Some historical regression tests require an earlier Git object or round-one simulation outputs. The isotonic comparison uses scikit-learn if available. Tests report missing optional inputs as skips.

### Figures and numerical checks

```bash
python reproduce/figures/build_figures.py
python reproduce/analysis/verify_threshold.py
python reproduce/analysis/fleet_cost/extract_fleet_cost.py --check
python reproduce/analysis/ttft_tpot_decomp/verify_queue.py
python reproduce/verify_fleet_plans.py
python reproduce/analysis/fleet_cost/verify_service.py
python reproduce/analysis/rcut/extract_rcut_b4s.py --check
python reproduce/analysis/hicache/extract_hicache.py --check
```

The figure driver draws all eight paper PDFs from the input tables in a temporary directory, embeds Type 1 fonts, checks the plotted cohorts and simulation summaries, and saves the PDFs in `results/redrawn/`. It compares each output to `paper/figures/`. Add `--strict` to fail on a byte difference. Different platforms, compression libraries or font tools may change PDF bytes. To check an existing redraw, run `python reproduce/figures/check_figs.py --strict`. The checker compares 324 simulation cells. The additional 36 high-volume BurstGPT subset rows require separate trace filtering. Trace origins and licences are recorded in [the derived data notes](reproduce/analysis/regime/derived/README.md).

The threshold check fits a backlog transition from 23 classified cuts at 300,000 tokens. It also reports seed sensitivity and the effect of assigning the undecided run to either class. For the four-replica comparison, measure session latency from scheduled arrival, including gate wait. Across three seeds, the ratio of median latencies for uncapped and capped escape routing was 6.35 (283.5 s versus 44.6 s). Both medians use the same base arrivals in [3,000, 7,000) s and retain unfinished sessions through censoring bounds.

The queue check uses ratios of window means within each run. Server histogram populations can differ across stages. The decode residual approximates the difference of aggregate means. For the exact archived raw runs, the following optional command accepts local paths and checks all 91 aggregate windows against the supplied summary. Raw engine logs are not distributed.

```bash
python reproduce/analysis/ttft_tpot_decomp/extract_ttft_tpot.py \
  --delta-root /path/to/records --fleet-root /path/to/fleet_runs_2026-12
```

The records directory contains `runs_<job>/` and `t8celle_pulls/`. Each fleet run has four `metrics_e*.csv` files under `<job>/F-<arm>-s<seed>/<timestamp>/`. Recomputed telemetry goes into `results/telemetry/` by default. With the corresponding `requests.csv` files, run `python reproduce/figures/prep_fig_trajectories.py` with the same two root arguments to verify the 609 plotted trajectory bins.

### Preview workloads offline

```bash
export PYTHONPATH=src
python -m agentload plan --config configs/agentload_p2_open.yaml \
  --set server.base_url=http://127.0.0.1:30000 --set run.duration_s=120 \
  --set arrivals.rate=0.0715 --set gate.n_cap=20
python -m agentload plan --config configs/fleet/ec4_example.yaml
```

The short example overrides the template's one-hour horizon and placeholder arrival rate. It uses the paper's default reference rate as an illustrative input. With seed 0 it plans eight sessions and 105 turns. The EC4 example uses four local endpoint placeholders, a lossless cap of 32 active sessions per replica and seed 820. It plans 10,391 sessions including a targeted 400-session burst. The offline verifier reconstructs the 18 measured plans in `runlists/fleet_F1_*.tsv` through `fleet_F6_*.tsv` and checks all 184,493 session rows against archived SHA-256 digests after line-ending normalization. F7 to F9 are additional controls. F9 uses shedding.

### Run a client against an existing engine

For live operation, start a compatible endpoint exposing `/v1/completions`, select the served model and measure the reference rate appropriate for that engine and workload. The example assumes Qwen2.5-7B-Instruct on local port 30000. The client appends the completions path to the base URL.

```bash
export PYTHONPATH=src
python -m agentload run --config configs/agentload_p2_open.yaml \
  --set server.base_url=http://127.0.0.1:30000 --set run.duration_s=120 \
  --set arrivals.rate=0.0715 --set gate.n_cap=20 --out-root logs/demo_run
```

### Build the named preprint

The release includes the complete `paper/preprint.bbl`. Keep this file in place and use pdfLaTeX directly. Running BibTeX without the original bibliography databases can overwrite the supplied references. If this has happened, restore a clean copy of `preprint.bbl` from the same revision first.

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error preprint.tex
pdflatex -interaction=nonstopmode -halt-on-error preprint.tex
pdflatex -interaction=nonstopmode -halt-on-error preprint.tex
```

## Citation

If you find this code, analysis, or benchmark suite useful in your research, please cite:

```bibtex
@article{valse2026thrashing,
  title   = {Prefix-Cache Thrashing: Stability Limits and Admission Control in {LLM} Agent Serving},
  author  = {Valse, Akshat and Samani, Mahdi and Jannesari, Ali},
  journal = {arXiv preprint arXiv:2612.29390},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.29390}
}
```

## License

- Software and scripts: **MIT License** (see [LICENSE](LICENSE)).
- Processed experimental summary tables and figure CSVs: **CC BY 4.0** (see [LICENSE-DATA](LICENSE-DATA)).
- Third-party trajectory statistics attributions (`mini-SWE-agent` / `SWE-bench Verified` and `SyFI TraceLab`): see [NOTICE](NOTICE).

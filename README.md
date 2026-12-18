# Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving

Code, discrete-event simulator, benchmark harness, admission controllers, and figure/table reproduction scripts for the paper:

**Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving**  
Akshat Valse, Mahdi Samani, and Ali Jannesari (Iowa State University)  
Paper: [arXiv:2612.29390](https://arxiv.org/abs/2612.29390) (supersedes and extends the earlier technical report [arXiv:2611.08902](https://arxiv.org/abs/2611.08902), whose archive remains at [AkshatValse/surviving-llm-stampede](https://github.com/AkshatValse/surviving-llm-stampede))

## Overview

Multi-turn tool-using LLM agents repeatedly resubmit growing conversation prefixes across dozens of turns separated by external tool calls. Prefix caching (`RadixCache` in SGLang, Automatic Prefix Caching in vLLM) retains prior turns' key-value (KV) blocks in GPU memory so follow-up turns prefill only newly appended tool outputs. When an admission surge exceeds the KV pool's working-set budget, however, queued admissions evict the cached prefixes of sessions waiting in tool execution. Every returning turn then suffers a full-context cache miss (inflating prefill tokens roughly 20x on multi-turn coding workloads), which slows service, stretches inter-turn waiting times, and locks the engine into self-sustaining **prefix-cache thrashing** at arrival rates well below normal hit-regime capacity.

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

## Quick Start

### 1. Environment Setup

Requires Python 3.11+ (tested with Python 3.12):

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the Test Suite

```bash
pytest
```

### 3. Regenerate Paper Figures

All paper plots in `reproduce/figures/` build directly from the processed per-run CSV summaries in `reproduce/figures/data/`:

```bash
cd reproduce/figures
python3 make_fig_pair.py
python3 make_fig_boundary.py
python3 make_fig_certificate.py
python3 make_fig_life.py
python3 make_fig_trajectories.py
python3 make_fig_outcomes.py
```

### 4. Run the Load Generator Against a Live SGLang or vLLM Endpoint

Start an OpenAI-compatible serving endpoint (for example, SGLang with RadixCache enabled on port `30000`), then drive a multi-turn workload with or without session-level admission control using `agentload`:

```bash
PYTHONPATH=src python3 -m agentload.cli \
  --config configs/agentload_p2_open.yaml \
  --base-url http://127.0.0.1:30000/v1 \
  --out-dir logs/demo_run
```

For multi-replica sticky + escape routing with per-replica active-session caps, see `src/agentload/router.py` and `configs/fleet/`.

### 5. Build the Preprint PDF

From `paper/` with TeX Live (`pdflatex` + `bibtex`):

```bash
cd paper
pdflatex preprint
bibtex preprint
pdflatex preprint
pdflatex preprint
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

# Derived arrival counts (10-second windows)

Each `*.csv` here has two columns, `window_start_s` (seconds from the trace origin) and `count` (arrivals in that
10-second window). `*.csv.meta.json` holds the number of arrivals, the span, the origin and the parameters.
The raw files are in `COORD/icml-2027/accept_2026-11-30/regime_raw/<dataset>/` (outside the repository, one directory per
dataset, about 5.7 GB). Every command is in `scripts/run_derive_*.sh`; the downloads are in `scripts/download_raw.sh`.
`RAW_SHA256.txt` lists the SHA-256 of every raw file. `TRACE_STATS.md` holds the burstiness numbers.

All raw files are treated as untrusted data: they are only parsed (`python -I scripts/derive_counts.py RAW ...`), never executed.
Python: the PC venv (3.12). The tool: `scripts/derive_counts.py` (arguments: raw file(s), `--time-col`, optional
`--group-col`, `--filter`, `--time-unit`, `--window 10`, `--clip`, `--out`).

Licences: Creative Commons CC BY 4.0 (BurstGPT, the Azure traces, FreeInference), Apache-2.0 (Mooncake, Qwen-Bailian).
All of them allow use with attribution and publication of derived counts (aggregates of timestamps carry no content);
cite the papers below. The Mooncake trace files have no licence of their own: the repository is Apache-2.0
(the README of the release does not say more), so treat them as Apache-2.0 and cite.

## What each dataset is

| dataset (derived files) | source | paper | licence | span | requests | fields used |
|---|---|---|---|---|---|---|
| BurstGPT 1+2 (`burstgpt_12_*`) | github.com/HPMLL/BurstGPT, release v2.0 (`BurstGPT_1.csv`, `BurstGPT_2.csv`) | Wang et al., BurstGPT: A Real-World Workload Dataset to Optimize LLM Serving Systems, KDD 2025, arXiv 2401.17644 | CC BY 4.0 (LICENSE of the repository) | 121 days, one clock | 5,288,173 | `Timestamp` (integer seconds from 0:00 of day 1, local time), `Model` (ChatGPT, GPT-4), `Log Type` (conversation, API); also request and response tokens |
| BurstGPT 3 (`burstgpt_3_*`) | same, `BurstGPT_3.csv` | same | CC BY 4.0 | 110 days, later period (raw clock starts at day 225; gap to file 2) | 5,344,021 | same plus `Session ID` (conversation mode only), `Elapsed time` |
| Azure LLM 2023 (`azure23_code`, `azure23_conv`) | github.com/Azure/AzurePublicDataset `data/AzureLLMInferenceTrace_{code,conv}.csv` | Patel et al., Splitwise, ISCA 2024 | CC BY 4.0 | about 1 hour (2023-11-16 18:15 to 19:14 in the file; the dataset page says 11 November) | code 8,819; conv 19,366 | `TIMESTAMP`, `ContextTokens`, `GeneratedTokens` |
| Azure LLM 2024 (`azure24_code`, `azure24_conv`) | same repository, release `dataset-llm-2024`, `AzureLLMInferenceTrace_{code,conv}_1week.csv` (692 MB, 1.1 GB) | Stojkovic et al., DynamoLLM, HPCA 2025, arXiv 2408.00741 | CC BY 4.0 | 7 days each (code 2024-05-10 to 16, conv 2024-05-12 to 18, UTC) | code 16,803,695; conv 27,303,835 | same three fields |
| Azure multimodal (`azure_lmm_multimodal`) | same repository, `data/AzureLMMInferenceTrace_multimodal.csv.gz` | Qiu et al., ModServe, SoCC 2025 | CC BY 4.0 | 7 days (2024-10-15 to 22, UTC) | 1,000,000 | `TIMESTAMP`, `NumImages`, `ContextTokens`, `GeneratedTokens` |
| GitHub Copilot coding agent (`copilot_*`) | same repository, release `ghcp-coding-agent-2026`, `date.2026-06-0{3..7}.tar.gz` | Liu et al., Agentic Coding in the Wild: Characterizing GitHub Copilot Traces at Production Scale, arXiv 2608.00101 | CC BY 4.0 | 5 of the 7 released days (Wed 2026-06-03 to Sun 06-07, UTC); the full week is 3.8 GB, over the 2 GB limit | 301k sessions, 9.3M LLM calls in the full week; here 184,542 session starts (`TRACE_STATS.md` shows 184,541: it drops the last, partial 10-s window), 692,221 user turns, 5,727,289 LLM calls | per session: turns, `llm_calls[].timestamp` (UTC, ns), `initiator_type` (user or agent), tokens (prompt, completion, cached); no text |
| FreeInference agentic (`freeinference_*`) | huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace, `release/<week>/processed/requests.parquet` | From Requests to Sessions: A Large-Scale Characterization of Human-Driven Agentic Workloads (the dataset card; authors not read) | CC BY 4.0 | the first 10 of 16 weekly files, 2026-05-17 to 2026-07-25 (the later weeks are up to 0.5 GB each; 1.4 GB kept) | 399,461 requests; 5,146 first requests (step 0, subagent sessions included) | `session_id`, `step`, `start_ms`, `end_ms`, `ttft_ms`, tokens, `block_ids` |
| Mooncake FAST'25 (`mooncake_*`) | github.com/kvcache-ai/Mooncake `FAST25-release/traces/` and `arxiv-trace/` | Qin et al., Mooncake (FAST 2025; arXiv 2407.00079, A KVCache-centric Disaggregated Architecture for LLM Serving); the trace paper is the FAST'25 PDF in the same release folder | Apache-2.0 (repository) | one hour each | conversation 12,031; tool and agent 23,608; synthetic 3,993 (generated Poisson arrivals from public datasets: not a measured arrival process, a control); arxiv trace 23,608 | `timestamp` (ms from start), `input_length`, `output_length`, `hash_ids` (512-token blocks) |
| Qwen-Bailian (`qwen_*_requests`, `qwen_*_roots`) | github.com/alibaba-edu/qwen-bailian-usagetraces-anon (Git LFS) | Wang et al., KVCache Cache in the Wild, USENIX ATC 2025 (arXiv 2506.02634) | Apache-2.0 | two hours each (traces A chat, B API, thinking, coder) | A 43,058 (23,101 roots); B 172,800 (all roots); thinking 10,812; coder 43,011 | `timestamp` (s), `chat_id`, `parent_chat_id` (-1 for the first request of a conversation: `_roots` files count these), `turn`, `input_length`, `output_length`, `hash_ids` |

Notes that matter for use:

- Only the Copilot traces and FreeInference are agent traces with real arrival times. Copilot: a session is a run of
  an agent (several user turns, each many LLM calls), so `copilot_sessions` is the session arrival process and
  `copilot_userturns` the turn arrival process. Session start is the first call time found in the shard; 127 of the
  11,129 sessions of 2026-06-07 started before the clip (resumed sessions) and are dropped; the first hours of
  2026-06-03 miss sessions filed under 06-02 that were still running, so the first day is slightly low. The numbers
  of dropped arrivals are in the meta files (`n_dropped_outside_clip`).
- The 5-day Copilot window has 3 weekdays and 2 weekend days: weekday and weekend rates differ a lot, which the
  threshold fractions against the trace mean show as exceedance.
- FreeInference is small (0.066 requests/s on average, 5,146 session starts in 70 days): a thin gateway, not a
  production fleet.
- BurstGPT timestamps are integer seconds; the counts at 10 s are exact to that resolution. Files 1 and 2 are
  concatenated (one clock); file 3 is a separate trace. The grouped files (`_model_`, `_log_`) stop at their own last
  arrival.
- Qwen traceB has exactly 172,800 requests in 7,200 s (24.00 per second, every request a root): a round number that
  suggests the released file was resampled to a fixed rate; its 10 s dispersion is still 8.2, so it is not smooth.
- Azure code (2024-05-10..16) and conversation (05-12..18) are different weeks: they do not share a clock.
- The Azure 2023 and Mooncake traces cover about one hour: no 10-minute or hourly statistics, no daily cycle.

## Not usable, and why

- ServeGen (Alibaba, NSDI 2026, arXiv 2505.09999; github.com/alibaba/ServeGen, Apache-2.0): the data are fitted per-client
  models per 10-minute chunk (rate, distribution family, shape parameters in `chunk-N-trace.csv`), not request arrival times;
  the 10-second counts cannot be derived. Not downloaded. The only use would be a 10-minute rate series summed over clients.
- LMCache agentic traces (huggingface.co/datasets/sammshen/lmcache-agentic-traces, CC BY 4.0): 787 sessions with
  `pre_gap` (delay before each request) but no absolute arrival time of a session: no arrival process across sessions.
  Useful only as a within-session gap distribution. Not downloaded.
- Green-Lab customer-service agent traces (tau2): only the search snippet of the card was read (conversation history, tool catalog, output length per turn;
  no timestamps mentioned). Not downloaded, not checked further.
- Azure pod, VM and Functions traces: not LLM requests.
- The full Copilot week (3.8 GB) and FreeInference weeks 11 to 16: over the size limit; two Copilot days (06-01, 06-02) and six weeks left out.
- Hugging Face `viewer/` parquet copies and `*.jsonl.zst` day files of FreeInference: duplicates of the processed requests.

## What is in git

Only the four count files the study reads (`copilot_sessions.csv`, `azure24_code.csv`, `azure24_conv.csv`,
`burstgpt_12_all.csv`) and their `.meta.json` are committed, with this README, `TRACE_STATS.md`, `RAW_SHA256.txt`, the
known-answer outputs (`kat_*.txt`) and the simulator note's files (`note_*`). The other count files (about 147 MB: the other
BurstGPT groupings and file 3, Azure 2023 and multimodal, Copilot turns and calls, FreeInference, Mooncake, Qwen-Bailian) are
listed in the study's `.gitignore`; they are rebuilt from the raw downloads (`scripts/download_raw.sh`, hashes in
`RAW_SHA256.txt`) with `scripts/run_derive_agent_traces.sh`, `scripts/run_derive_azure24_mooncake_qwen.sh` and
`scripts/run_derive_burstgpt_azure23.sh`.

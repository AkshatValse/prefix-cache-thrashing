#!/bin/bash
# Exact commands that produced derived/azure24_*, mooncake_* and qwen_*.
PY="/c/Users/Akshat/Desktop/Claude Code/.venvs/nova-research/Scripts/python.exe"
S="/c/Users/Akshat/Desktop/Claude Code/Nova-Research-wt/icml-cut8/paper_icml/v4/analysis_2026-11-30/regime"
R="/c/Users/Akshat/Desktop/Claude Code/Nova-Research-wt/COORD/icml-2027/accept_2026-11-30/regime_raw"
D="$S/derived"
d() { "$PY" -I "$S/scripts/derive_counts.py" "$@"; }

# Azure 2024: one week each (code May 10-16, conversation May 12-18), UTC
d "$R/azure_llm_2024/AzureLLMInferenceTrace_code_1week.csv" --time-col TIMESTAMP --time-unit iso --out "$D/azure24_code.csv"
d "$R/azure_llm_2024/AzureLLMInferenceTrace_conv_1week.csv" --time-col TIMESTAMP --time-unit iso --out "$D/azure24_conv.csv"

# Mooncake FAST'25: one hour each, timestamp in ms from the trace start
for f in conversation toolagent synthetic; do
  d "$R/mooncake_fast25/${f}_trace.jsonl" --time-col timestamp --time-unit ms --out "$D/mooncake_${f}.csv"
done
d "$R/mooncake_fast25/mooncake_trace.jsonl" --time-col timestamp --time-unit ms --out "$D/mooncake_arxiv.csv"

# Qwen Bailian: two hours each, timestamp in seconds. All requests, and root requests only
# (parent_chat_id = -1: the first request of a conversation, i.e. a session arrival).
for f in traceA traceB thinking coder; do
  d "$R/qwen_bailian/qwen_${f}_blksz_16.jsonl" --time-col timestamp --time-unit s --out "$D/qwen_${f}_requests.csv"
  d "$R/qwen_bailian/qwen_${f}_blksz_16.jsonl" --time-col timestamp --time-unit s --filter parent_chat_id=-1 --out "$D/qwen_${f}_roots.csv"
done

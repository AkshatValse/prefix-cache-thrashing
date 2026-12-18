#!/bin/bash
# Exact commands that produced derived/burstgpt_* and derived/azure23_* and azure_lmm_2025_*.
PY="/c/Users/Akshat/Desktop/Claude Code/.venvs/nova-research/Scripts/python.exe"
S="/c/Users/Akshat/Desktop/Claude Code/Nova-Research-wt/icml-cut8/paper_icml/v4/analysis_2026-11-30/regime"
R="/c/Users/Akshat/Desktop/Claude Code/Nova-Research-wt/COORD/icml-2027/accept_2026-11-30/regime_raw"
D="$S/derived"
d() { "$PY" -I "$S/scripts/derive_counts.py" "$@"; }

# BurstGPT: files 1 and 2 share one clock (121 days); file 3 is a later period (110 days).
d "$R/burstgpt/BurstGPT_1.csv" "$R/burstgpt/BurstGPT_2.csv" --time-col Timestamp --window 10 --out "$D/burstgpt_12_all.csv"
d "$R/burstgpt/BurstGPT_1.csv" "$R/burstgpt/BurstGPT_2.csv" --time-col Timestamp --group-col Model --window 10 --out "$D/burstgpt_12_model_{group}.csv"
d "$R/burstgpt/BurstGPT_1.csv" "$R/burstgpt/BurstGPT_2.csv" --time-col Timestamp --group-col "Log Type" --window 10 --out "$D/burstgpt_12_log_{group}.csv"
d "$R/burstgpt/BurstGPT_3.csv" --time-col Timestamp --window 10 --out "$D/burstgpt_3_all.csv"
d "$R/burstgpt/BurstGPT_3.csv" --time-col Timestamp --group-col Model --window 10 --out "$D/burstgpt_3_model_{group}.csv"
d "$R/burstgpt/BurstGPT_3.csv" --time-col Timestamp --group-col "Log Type" --window 10 --out "$D/burstgpt_3_log_{group}.csv"

# Azure 2023 (about one hour; code and conversation services)
d "$R/azure_llm_2023/AzureLLMInferenceTrace_code.csv" --time-col TIMESTAMP --time-unit iso --out "$D/azure23_code.csv"
d "$R/azure_llm_2023/AzureLLMInferenceTrace_conv.csv" --time-col TIMESTAMP --time-unit iso --out "$D/azure23_conv.csv"

# Azure multimodal 2025 release (one week, Oct 2024)
d "$R/azure_lmm_2025/AzureLMMInferenceTrace_multimodal.csv.gz" --time-col TIMESTAMP --time-unit iso --out "$D/azure_lmm_multimodal.csv"

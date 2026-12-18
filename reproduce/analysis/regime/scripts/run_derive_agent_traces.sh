#!/bin/bash
# Exact commands that produced derived/copilot_* and derived/freeinference_*.
PY="/c/Users/Akshat/Desktop/Claude Code/.venvs/nova-research/Scripts/python.exe"
S="/c/Users/Akshat/Desktop/Claude Code/Nova-Research-wt/icml-cut8/paper_icml/v4/analysis_2026-11-30/regime"
R="/c/Users/Akshat/Desktop/Claude Code/Nova-Research-wt/COORD/icml-2027/accept_2026-11-30/regime_raw"
D="$S/derived"
d() { "$PY" -I "$S/scripts/derive_counts.py" "$@"; }

# GitHub Copilot coding-agent sessions, 2026-06-03 .. 2026-06-07 UTC (Wed-Sun; five of the seven released days).
# Times are ISO strings in UTC. Arrivals outside the five days (calls of sessions filed under another day) are dropped.
C="$R/azure_copilot_agent_2026"
FILES=("$C"/date.2026-06-0{3,4,5,6,7}.tar.gz)
CLIP=(2026-06-03T00:00:00 2026-06-08T00:00:00)
# session start (the first call of the session)
d "${FILES[@]}" --time-col "turns[].llm_calls[].timestamp" --reduce-min --time-unit iso --clip "${CLIP[@]}" --jobs 4 --out "$D/copilot_sessions.csv"
# user turn start (an LLM call started by the user)
d "${FILES[@]}" --time-col "turns[].llm_calls[initiator_type=user].timestamp" --time-unit iso --clip "${CLIP[@]}" --jobs 4 --out "$D/copilot_userturns.csv"
# every LLM call
d "${FILES[@]}" --time-col "turns[].llm_calls[].timestamp" --time-unit iso --clip "${CLIP[@]}" --jobs 4 --out "$D/copilot_llmcalls.csv"

# FreeInference agent gateway, first 10 weeks of 16 downloaded, 2026-05-17 .. 2026-07-25 (UTC), start_ms of each LLM request
F="$R/freeinference_agentic"
FCLIP=(2026-05-17T00:00:00 2026-07-26T00:00:00)
d "$F"/requests_*.parquet --time-col start_ms --time-unit ms --clip "${FCLIP[@]}" --jobs 4 --out "$D/freeinference_requests.csv"
# first request of each session (step 0; subagent sessions included)
d "$F"/requests_*.parquet --time-col start_ms --time-unit ms --filter step=0 --clip "${FCLIP[@]}" --jobs 4 --out "$D/freeinference_sessionstarts.csv"

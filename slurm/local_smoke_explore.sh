#!/usr/bin/env bash
# LOCAL smoke test of the exploratory job glue (MODE=explore: RUNS parsing, banner, server launch, probe, flush + canary, runs,
# labels, post-analysis) against the mock server. Never touches SLURM or Nova. Usage:
#   ENV_GEN=/opt/anaconda3 slurm/local_smoke_explore.sh
# Runs two tiny mock-scale cells (an X1-style batch, capped, and an X2-style closed population with two resets) unless RUNS is set.
set -u -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$HERE/.." && pwd)"
: "${ENV_GEN:?set ENV_GEN to a python prefix with aiohttp/numpy/pandas/pyyaml, e.g. /opt/anaconda3}"
export MODE=explore ENGINE_LABEL="mock-explore" SEEDS=0 OUTPUT_FEEDBACK="${OUTPUT_FEEDBACK:-server}"
export RESULTS_ROOT="${RESULTS_ROOT:-$(mktemp -d)}" PORT="${PORT:-18095}" GAP_S=1 HEALTH_TIMEOUT_S=30
export POLICY=fcfs REFRESH=1 LPM_INF=0 REPO_DIR
SMALL="--set workload.initial_context_tokens=200 --set workload.new_prompt_tokens=55 --set workload.decode_tokens=10 --set workload.tool_time_mean_s=0.3 --set run.preflight_wait_s=10 --set metrics.interval_s=1"
if [ -z "${RUNS:-}" ]; then
  X1="--set arrivals.batch.n=12 --set workload.mean_turns=3 --set workload.max_turns=5 --set run.duration_s=40"
  X2="--set arrivals.closed_n=4 --set run.duration_s=10 --set workload.mean_turns=40 --set workload.max_turns=40 --set workload.context_reset.first_s=3 --set workload.context_reset.period_s=3 --set workload.context_reset.pause_s=1"
  RUNS="configs/icml_explore/x1_batch.yaml"
  # build ";--set k=v" fields from the option strings (one --set per field)
  fields() { local out="" w; set -- $1; while [ $# -gt 0 ]; do out="$out;$1 $2"; shift 2; done; echo "$out"; }
  RUNS="configs/icml_explore/x1_batch.yaml$(fields "$X1 $SMALL");cell=smoke_x1_cap4;--set gate.n_cap=4|configs/icml_explore/x2_closed_reset.yaml$(fields "$X2 $SMALL");cell=smoke_x2"
fi
export RUNS
mkdir -p "$RESULTS_ROOT"
source "$REPO_DIR/slurm/common.sh"
source "$REPO_DIR/slurm/engine_mock.sh"
job_main
echo "SMOKE RESULTS: $RESULTS_ROOT"

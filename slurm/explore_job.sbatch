#!/usr/bin/env bash
#SBATCH --job-name=pm-explore
#SBATCH --account=jannesar-lab
#SBATCH --partition=nova
#SBATCH --qos=normal
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=nova22-amp-7
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#
# EXPLORATORY runs only (ICML follow-up of the prefix-cache-trap preprint: X1 synchronous rollout batch, X2 weight-update resets).
# Billed to the SwaPP lab allocation (jannesar-lab / nova / normal), NOT to the COMS 6250 course account that the registered jobs
# (slurm/sglang_job.sbatch) use. NOT pre-registered: every run is labelled meta.engine_label=explore-<cell> and
# meta.notes="EXPLORATORY (not registered)", and results go to results/icml_explore/. Nothing run here is a registered test.
# Walk-through, examples and limits: notes/ICML_EXPLORE_HARNESS.md.
#
# One A100: start SGLang exactly as the registered FCFS cells do (POLICY=fcfs, REFRESH=1, LPM_INF=0, flags of
# slurm/engine_sglang.sh), then run the RUNS list in order, each after the flush + canary start-state check (or on a fresh server).
#
# Node class: --exclude=nova22-amp-7 as in the registered jobs (its GPU model is unverified). On top of that the job refuses to
# run unless nvidia-smi reports 'NVIDIA A100 80GB PCIe, 81920 MiB' (EXPLORE_HW_REF; ALLOW_HW_MISMATCH=1 overrides). Each run's
# meta.notes carries kv_pool_tokens=<the engine's max_total_num_tokens>; the run table warns (and --refuse-mixed-hardware exits 3)
# when its runs differ in hardware string or pool size, so X1 arms submitted as separate jobs cannot be mixed silently.
#
# Before sbatch:  env | grep ^SBATCH_   (must print nothing, or only correct values: they override the #SBATCH lines)
#                 mkdir -p logs
# Submit from the repo root, e.g. (X1, B=256 capped at 64, native KV pool):
#   sbatch --export=ALL,KV_TOKENS=native,RUNS="configs/icml_explore/x1_batch.yaml;--set gate.n_cap=64" slurm/explore_job.sbatch
#
# ---------------------------------------------------------------- Parameters (env vars)
#  RUNS        REQUIRED. "cfg1.yaml[;cell=NAME][;--set k=v][;--seed N]...|cfg2.yaml[;...]": runs separated by |, fields by ;. Config
#              paths are relative to the repo root. cell defaults to the config stem plus the --set values (gate.n_cap=64 ->
#              x1_batch-gate.n_cap-64); a KV_TOKENS=native job appends -native. Values may contain blanks, not ; or |.
#              Parsed and every config validated before the engine starts (python -m agentload.explore_spec).
#  KV_TOKENS   KV pool cap in tokens (default 300000, as the registered cells); native = the engine's own pool (~1M tokens).
#  FRESH_SERVER 1 -> restart the server before every run after the first (default 0: flush + canary check between runs).
#  OUTPUT_FEEDBACK  server (default and the only registered setting) | synthetic.
#  GAP_S, RUN_OVERHEAD_S, TIME_MARGIN_S, STARTUP_ALLOW_S  wall-time budget (the job refuses to start runs that do not fit --time).
#  RESULTS_ROOT  default results/icml_explore.   PORT, HF_REVISION, STRICT_FLUSH, STRICT_FLAGS, ENV_SGLANG, ENV_GEN, HF_HOME: as
#              slurm/sglang_job.sbatch.
# POLICY and REFRESH are fixed (fcfs, 1): the registered FCFS cell.

# ---- BILLING GUARD (explore job: the SwaPP lab allocation only; same structure as the guard of the registered .sbatch files) ----
# SBATCH_* variables in the submitting shell override the #SBATCH lines above. Refuse to run unless the allocation really is the lab's
# jannesar-lab / nova / normal. Values come from the job environment, falling back to `scontrol show job`.
# Before submitting, also run:  env | grep ^SBATCH_
_ctx() {   # _ctx ENV_VAR_NAME SCONTROL_KEY
  local v; eval "v=\${$1:-}"
  if [ -z "$v" ] && [ -n "${SLURM_JOB_ID:-}" ] && command -v scontrol >/dev/null 2>&1; then
    v=$(scontrol show job "$SLURM_JOB_ID" -o 2>/dev/null | tr ' ' '\n' | sed -n "s/^$2=//p" | head -1)
  fi
  echo "$v"
}
_acct=$(_ctx SLURM_JOB_ACCOUNT Account); _part=$(_ctx SLURM_JOB_PARTITION Partition); _qos=$(_ctx SLURM_JOB_QOS QOS)
if [ "$_acct" != "jannesar-lab" ] || [ "$_part" != "nova" ] || [ "$_qos" != "normal" ]; then
  echo "FATAL: wrong or unknown SLURM context: account='$_acct' partition='$_part' qos='$_qos' (want jannesar-lab / nova / normal). SBATCH_* in env: $(env | grep '^SBATCH_' | tr '\n' ' ')" >&2
  exit 2
fi
unset -f _ctx; unset _acct _part _qos
# ---- end billing guard ---------------------------------------------------------------------------------------

set -u -o pipefail
: "${RUNS:?RUNS must list the runs, e.g. RUNS=\"configs/icml_explore/x1_batch.yaml;--set gate.n_cap=64\"}"
MODE=explore
# the registered FCFS cell, not overridable
if [ "${POLICY:-fcfs}" != "fcfs" ] || [ "${REFRESH:-1}" != "1" ] || [ "${LPM_INF:-0}" != "0" ]; then
  echo "FATAL: explore jobs run the registered FCFS cell: POLICY=fcfs REFRESH=1 LPM_INF=0 (got POLICY=${POLICY:-} REFRESH=${REFRESH:-} LPM_INF=${LPM_INF:-})" >&2
  exit 2
fi
export POLICY=fcfs REFRESH=1 LPM_INF=0
: "${OUTPUT_FEEDBACK:=server}"
: "${RESULTS_ROOT:=results/icml_explore}"
: "${SEEDS:=0}"
if [ -z "${ENGINE_LABEL:-}" ]; then
  ENGINE_LABEL="explore"; if [ "${KV_TOKENS:-}" = "native" ]; then ENGINE_LABEL="explore-native"; fi   # per-run labels are explore-<cell>
fi
export MODE ENGINE_LABEL SEEDS OUTPUT_FEEDBACK RESULTS_ROOT RUNS
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
source "$REPO_DIR/slurm/common.sh"
source "$REPO_DIR/slurm/engine_sglang.sh"
job_main

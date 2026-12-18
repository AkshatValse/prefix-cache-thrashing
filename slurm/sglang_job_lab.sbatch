#!/usr/bin/env bash
#SBATCH --job-name=pm-sglang-lab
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
# The REGISTERED job (slurm/sglang_job.sbatch) billed to the SwaPP lab allocation (jannesar-lab / nova / normal) instead of the
# COMS 6250 course account (Akshat, 2026-11-07, for the ICML real-trace cell). Everything after the billing guard is the
# registered script's code byte for byte, apart from the CELL_HW_REF pin before job_main, and it runs the same glue
# (slurm/common.sh, slurm/engine_sglang.sh): MODE=smoke | miss | closed | cap | burst, the same flags, flush and canary checks,
# wall-time budget, hardware checks against calibration.json and the same `analysis.prereg check-job` for MODE=burst.
# tests/test_sglang_lab_job.py checks both properties. Parameters, examples and the E0a -> Stage C -> E0b -> registration -> E2
# order: see the header of slurm/sglang_job.sbatch.
#
# One addition, before the glue starts and only when CELL_HW_REF is set: the job refuses to run unless nvidia-smi's
# "name, memory.total" matches CELL_HW_REF, a shell pattern: an exact string ("NVIDIA A100 80GB PCIe, 81920 MiB") or a glob
# ("NVIDIA A100*80GB*, 81920 MiB": any 80 GB A100, for a cell's first jobs before its string is known). ALLOW_HW_MISMATCH=1 overrides. The lab partition's A100 nodes are of
# several builds (nova21-gpu-*, nova22-amp-*, nova22-gpu-4, nova23-amp-9), so a cell must be pinned to ONE node class at
# submission (--nodelist / --constraint) and CELL_HW_REF set to that class's string from the cell's first job: lambda_miss does not
# transfer across GPU variants, and cap/burst jobs already refuse a calibration made on other hardware.
#
# Before sbatch:  env | grep ^SBATCH_   (must print nothing, or only correct values: they override the #SBATCH lines)
#                 mkdir -p logs
# Example (the trace cell's E0a; the workload override goes in GEN_EXTRA, recorded in every run's config_effective.yaml):
#   sbatch --export=ALL,MODE=miss,OUTPUT_FEEDBACK=server,SEEDS="0 1 2",ENGINE_LABEL=sglang-nocache-mswe,GEN_EXTRA="--set ..." #          --constraint=nova21 slurm/sglang_job_lab.sbatch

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
: "${MODE:?MODE must be smoke|miss|closed|cap|burst}"
if [ -z "${ENGINE_LABEL:-}" ]; then
  if [ "$MODE" = "smoke" ]; then ENGINE_LABEL="sglang-smoke"
  elif [ "$MODE" = "miss" ]; then ENGINE_LABEL="sglang-nocache"
  elif [ "${LPM_INF:-0}" = "1" ]; then ENGINE_LABEL="sglang-lpminf"
  else ENGINE_LABEL="sglang-${POLICY:-fcfs}-r${REFRESH:-1}"; fi
  if [ "${KV_TOKENS:-}" = "native" ]; then ENGINE_LABEL="${ENGINE_LABEL}-native"; fi    # never mix pool sizes under one label
fi
: "${SEEDS:=0}"
export MODE ENGINE_LABEL SEEDS
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
source "$REPO_DIR/slurm/common.sh"
source "$REPO_DIR/slurm/engine_sglang.sh"
if [ -n "${CELL_HW_REF:-}" ]; then           # lab script only: pin the cell to one GPU build (see the header)
  _hw="$(hardware_string)"
  # shellcheck disable=SC2254  # CELL_HW_REF is a shell pattern on purpose
  case "$_hw" in
    $CELL_HW_REF) echo "hardware '$_hw' matches CELL_HW_REF '$CELL_HW_REF'" >&2 ;;
    *) if [ "${ALLOW_HW_MISMATCH:-0}" = "1" ]; then echo "WARNING: hardware '$_hw' differs from CELL_HW_REF '$CELL_HW_REF' (ALLOW_HW_MISMATCH=1)" >&2
       else echo "FATAL: hardware '$_hw' differs from CELL_HW_REF '$CELL_HW_REF' (ALLOW_HW_MISMATCH=1 runs anyway)" >&2; exit 2; fi ;;
  esac
  unset _hw
fi
job_main

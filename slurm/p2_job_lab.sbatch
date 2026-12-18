#!/usr/bin/env bash
#SBATCH --job-name=pm-p2-lab
#SBATCH --account=jannesar-lab
#SBATCH --partition=nova
#SBATCH --qos=normal
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=nova21
#SBATCH --exclude=nova22-amp-7
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.out
#
# The job of the later stages of the P2 engine test (stages 0, 2, 3a, 3b, 4a, 4b, 5 of FREEZE_A.md Sec. 7), billed to the SwaPP
# lab allocation. Package D2 of the second round of harness work; notes/P2_HARNESS_ROUND2_GLUE_2026-11-13.md says what a job
# does step by step and gives the exact sbatch command line. "FA" is results/icml_p2/engine_test/freeze_a/FREEZE_A.md at f4b4266.
#
# What is the same as slurm/sglang_job_lab.sbatch (the job script of stage 1, which this file leaves unchanged): the #SBATCH
# resources (one A100, 16 CPUs, 128G, the log path), the billing guard byte for byte (account jannesar-lab, partition nova, QoS
# normal; FA Sec. 2 line 464, plan J8), the glue slurm/common.sh and the launcher slurm/engine_sglang.sh, sourced unchanged, and the
# CELL_HW_REF pin before the job starts (FA Sec. 2 line 463). What is new: MODE is always p2; slurm/p2_common.sh is sourced
# after the two glue files; the settings of the cell are checked before anything runs (p2_check_cell_settings: CELL_HW_REF must
# be exactly "NVIDIA A100-SXM4-80GB, 81920 MiB", and the engine variables those of FA Sec. 2 lines 458-463); the job runs
# p2_job_main, whose registration check refuses any run that is not on the run list (FA Sec. 8 lines 1462-1465); and the file
# itself carries --constraint=nova21 and --no-requeue, which the stage 1 submissions gave on the command line.
#
# --time. The registered time limit of a job is the --time that the run list gives the job (FA Sec. 3.5 item 2 lines 821-823,
# Sec. 7.3 lines 1196-1198). The submission script passes it on the sbatch command line, which overrides the line above. The
# line above (10 minutes) is only what a job gets when the command line gives none: the registration check then refuses the
# job before the engine starts, because no list gives a job 10 minutes (no listed run fits in it), so a forgotten --time costs
# minutes of an allocation and starts no engine.
#
# Inputs (sbatch --export): REG_LIST, REG_SHA256, RUN_IDS, and the engine variables of the stage 1 jobs (ENV_GEN, ENV_SGLANG,
# HF_HOME, XDG_CACHE_HOME, CUDA_HOME_SHIM, HF_REVISION, OUTPUT_FEEDBACK=server, KV_TOKENS=300000, CELL_HW_REF, POLICY=fcfs,
# REFRESH=1; stage1_submit.sh lines 231-234). GEN_EXTRA must not be set: the registration check refuses a non-blank value.
#
# Before sbatch:  env | grep ^SBATCH_   (must print nothing, or only correct values: they override the #SBATCH lines)
#                 mkdir -p logs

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
if [ -n "${MODE:-}" ] && [ "$MODE" != "p2" ]; then
  echo "FATAL: this job script runs MODE=p2 only, got MODE='$MODE' (the stage 1 modes run from the stage 1 job script, slurm/sglang_job_lab.*, in this directory)" >&2
  exit 2
fi
MODE=p2
: "${ENGINE_LABEL:=sglang-fcfs-r1-p2}"
export MODE ENGINE_LABEL
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
source "$REPO_DIR/slurm/common.sh"
source "$REPO_DIR/slurm/engine_sglang.sh"
source "$REPO_DIR/slurm/p2_common.sh"
p2_check_cell_settings
if [ -n "${CELL_HW_REF:-}" ]; then           # the pin of slurm/sglang_job_lab.sbatch; CELL_HW_REF is the exact string here
  _hw="$(hardware_string)"
  # shellcheck disable=SC2254  # CELL_HW_REF is a shell pattern on purpose
  case "$_hw" in
    $CELL_HW_REF) echo "hardware '$_hw' matches CELL_HW_REF '$CELL_HW_REF'" >&2 ;;
    *) if [ "${ALLOW_HW_MISMATCH:-0}" = "1" ]; then echo "WARNING: hardware '$_hw' differs from CELL_HW_REF '$CELL_HW_REF' (ALLOW_HW_MISMATCH=1)" >&2
       else echo "FATAL: hardware '$_hw' differs from CELL_HW_REF '$CELL_HW_REF' (ALLOW_HW_MISMATCH=1 runs anyway)" >&2; exit 2; fi ;;
  esac
  unset _hw
fi
p2_job_main

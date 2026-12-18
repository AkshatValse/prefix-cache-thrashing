#!/usr/bin/env bash
#SBATCH --job-name=trap-fleet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.out
#
# The FLEET job (paper_icml/fleet_2026-12-03/SPEC.md Sec. 5): ONE WHOLE NODE of one partition, one single-GPU engine per card,
# one load generator driving them all. Account, partition, GPU request and time limit are NOT in this file: submit ONLY with
#   bash slurm/delta_submit.sh <partition> <HH:MM:SS> [--dry-run] MODE=fleet_smoke|fleet_run|fleet_calib VAR=VALUE...
# which picks this file for a fleet_* MODE, checks the plan (slurm/fleet_common.sh fleet_planned_s), prints the worst-case charge,
# runs sbatch --test-only and records the submission. Variables: the header of slurm/fleet_common.sh; operator steps:
# paper_icml/fleet_2026-12-03/RUN_STEPS_DELTA.md. The guard below is the one of slurm/delta_job.sbatch with this file's own modes.

# ---- GUARD (before anything else runs; exit 2). The context values come from the job environment, falling back to scontrol.
_ctx() {   # _ctx ENV_VAR_NAME SCONTROL_KEY
  local v; eval "v=\${$1:-}"
  if [ -z "$v" ] && [ -n "${SLURM_JOB_ID:-}" ] && command -v scontrol >/dev/null 2>&1; then
    v=$(scontrol show job "$SLURM_JOB_ID" -o 2>/dev/null | tr ' ' '\n' | sed -n "s/^$2=//p" | head -1)
  fi
  echo "$v"
}
_secs() {   # [D-]HH:MM:SS | HH:MM:SS | MM:SS -> seconds, empty if unparsable
  echo "$1" | awk '{ t = $0; d = 0; if (t ~ /^[0-9]+-/) { split(t, a, "-"); d = a[1]; t = a[2] }
    n = split(t, p, ":"); if (t !~ /^[0-9:]+$/ || n < 2 || n > 3) exit; if (n == 2) { h = 0; m = p[1]; s = p[2] } else { h = p[1]; m = p[2]; s = p[3] }
    print d * 86400 + h * 3600 + m * 60 + s }'
}
_fatal() { echo "FATAL: $*" >&2; exit 2; }
_acct=$(_ctx SLURM_JOB_ACCOUNT Account); _part=$(_ctx SLURM_JOB_PARTITION Partition)
_want_part="${DELTA_PARTITION:-gpuA100x4}"
[ -n "${DELTA_ACCOUNT:-}" ] || _fatal "DELTA_ACCOUNT is not set: the job refuses to start without the GPU account"
case "$DELTA_ACCOUNT" in *-gpu) ;; *) _fatal "DELTA_ACCOUNT='$DELTA_ACCOUNT' does not end in -gpu: only the GPU account may be billed" ;; esac
[ "$_acct" = "$DELTA_ACCOUNT" ] || _fatal "the job's account is '$_acct', DELTA_ACCOUNT is '$DELTA_ACCOUNT'. SBATCH_* in env: $(env | grep '^SBATCH_' | tr '\n' ' ')"
case "$_acct" in *-gpu) ;; *) _fatal "the job's account '$_acct' does not end in -gpu" ;; esac
[ "$_part" = "$_want_part" ] || _fatal "the job's partition is '$_part', DELTA_PARTITION is '$_want_part'"
# a fleet job registers nothing yet, but a requeue would start every engine again from the beginning: no -preempt partition
case "$_part" in *-preempt) _fatal "partition '$_part' is refused: a fleet job does not run on a -preempt partition" ;; esac
[ -n "${DELTA_TIME_LIMIT:-}" ] || _fatal "DELTA_TIME_LIMIT is not set: give the same value as --time"
_lim=$(_ctx SLURM_JOB_TIME_LIMIT_UNUSED TimeLimit)
if [ -z "$_lim" ] && command -v squeue >/dev/null 2>&1 && [ -n "${SLURM_JOB_ID:-}" ]; then _lim=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | tr -d ' '); fi
[ -n "$_lim" ] || _fatal "the job's time limit cannot be read (scontrol, squeue)"
[ "$(_secs "$_lim")" = "$(_secs "$DELTA_TIME_LIMIT")" ] && [ -n "$(_secs "$DELTA_TIME_LIMIT")" ] || _fatal "the job's time limit is '$_lim', DELTA_TIME_LIMIT is '$DELTA_TIME_LIMIT'"
case "${MODE:-}" in fleet_smoke|fleet_run|fleet_calib) ;; *) _fatal "MODE must be fleet_smoke|fleet_run|fleet_calib, got '${MODE:-}'" ;; esac
unset -f _ctx _secs _fatal; unset _acct _part _want_part _lim
# ---- end guard ---------------------------------------------------------------------------------------

set -u -o pipefail
REPO_DIR="${DELTA_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
export REPO_DIR
source "$REPO_DIR/slurm/fleet_common.sh"
fleet_main

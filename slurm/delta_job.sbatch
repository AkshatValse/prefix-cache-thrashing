#!/usr/bin/env bash
#SBATCH --job-name=trap-delta
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.out
#
# The Delta job: ONE WHOLE NODE of one partition, for the bring-up (B0) and the speed-check reference (C0) of
# notes/DELTA_BRINGUP_2026-11-14.md. Account, partition, GPU request and time limit are NOT in this file: the submission gives
# them (so a forgotten one is refused by the guard below, never defaulted):
#   sbatch --account="$DELTA_ACCOUNT" --partition="$DELTA_PARTITION" --gres=<gres of the partition> --time=HH:MM:SS \
#          --export=ALL,MODE=...,DELTA_ACCOUNT=...,DELTA_PARTITION=...,DELTA_TIME_LIMIT=HH:MM:SS,... slurm/delta_job.sbatch
# The exact lines for the six B0 jobs and the C0 jobs are in the note. Modes: b0_env, b0_tp, b0_cost, c0, runlist (the runs of one job of
# one run list: RUNLIST, RUNLIST_SHA256, RUNLIST_JOB, TREE_SHA256; note Sec. 14).
# Submit with slurm/delta_submit.sh (it checks the time limit against the plan, the balance and the SBATCH_* variables, runs
# sbatch --test-only and records the submission); by hand, before sbatch:  env | grep ^SBATCH_   (must print nothing: they override
# the lines above)   and   mkdir -p logs
#
# Maximum cost of a job in service units = (GPUs of the node) x (its time limit in hours); a 4-GPU node for 1 h is 4.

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
[ -n "${DELTA_ACCOUNT:-}" ] || _fatal "DELTA_ACCOUNT is not set: the job refuses to start without the GPU account (give it with --export=ALL,DELTA_ACCOUNT=... and --account=...)"
case "$DELTA_ACCOUNT" in *-gpu) ;; *) _fatal "DELTA_ACCOUNT='$DELTA_ACCOUNT' does not end in -gpu: only the GPU account may be billed" ;; esac
[ "$_acct" = "$DELTA_ACCOUNT" ] || _fatal "the job's account is '$_acct', DELTA_ACCOUNT is '$DELTA_ACCOUNT'. SBATCH_* in env: $(env | grep '^SBATCH_' | tr '\n' ' ')"
case "$_acct" in *-gpu) ;; *) _fatal "the job's account '$_acct' does not end in -gpu" ;; esac
[ "$_part" = "$_want_part" ] || _fatal "the job's partition is '$_part', DELTA_PARTITION is '$_want_part'"
# -interactive is allowed (twice the charge, 1 h at most, one job per user). -preempt is refused unless DELTA_ALLOW_PREEMPT=1: the bring-up
# modes register nothing, so a job that is preempted and run again from its start loses time, never a result; MODE=runlist keeps the markers
# of its runs (a requeued job skips the runs that are done or cut) and refuses a restart on a partition that is not a -preempt one. The
# header keeps --no-requeue: slurm/delta_submit.sh adds --requeue --open-mode=append for a -preempt partition with DELTA_ALLOW_PREEMPT=1 only.
case "$_part" in *-preempt) [ "${DELTA_ALLOW_PREEMPT:-0}" = "1" ] || _fatal "partition '$_part' is refused: no preempt partitions unless DELTA_ALLOW_PREEMPT=1 (a requeue breaks one fresh engine per run)" ;; esac
[ -n "${DELTA_TIME_LIMIT:-}" ] || _fatal "DELTA_TIME_LIMIT is not set: give the same value as --time"
_lim=$(_ctx SLURM_JOB_TIME_LIMIT_UNUSED TimeLimit)
if [ -z "$_lim" ] && command -v squeue >/dev/null 2>&1 && [ -n "${SLURM_JOB_ID:-}" ]; then _lim=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | tr -d ' '); fi
[ -n "$_lim" ] || _fatal "the job's time limit cannot be read (scontrol, squeue)"
[ "$(_secs "$_lim")" = "$(_secs "$DELTA_TIME_LIMIT")" ] && [ -n "$(_secs "$DELTA_TIME_LIMIT")" ] || _fatal "the job's time limit is '$_lim', DELTA_TIME_LIMIT is '$DELTA_TIME_LIMIT'"
case "${MODE:-}" in b0_env|b0_tp|b0_cost|c0|runlist) ;; *) _fatal "MODE must be b0_env|b0_tp|b0_cost|c0|runlist, got '${MODE:-}'" ;; esac
unset -f _ctx _secs _fatal; unset _acct _part _want_part _lim
# ---- end guard ---------------------------------------------------------------------------------------

set -u -o pipefail
REPO_DIR="${DELTA_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
export REPO_DIR
source "$REPO_DIR/slurm/delta_common.sh"
delta_main

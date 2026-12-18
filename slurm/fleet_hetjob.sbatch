#!/usr/bin/env bash
#SBATCH --job-name=trap-fleet-het
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.out
#
# The shape of the two components (nodes, ntasks, exclusive, mem, partition, GPUs, time) is given ONLY on the command line by
# slurm/delta_submit.sh (" : " form). This file carries no "#SBATCH hetjob" line, so the script cannot add or reshape a
# component (code review pass 2, 2026-12-03).
# ======================================================================================================================
# The MIXED fleet (SPEC Sec. 5, risk 7): ONE Slurm heterogeneous job, component 0 a whole gpuA100x4 node, component 1 a whole gpuA40x4
# node, one single-GPU engine per card (eight), ONE load generator on component 0 that reaches the engines of component 1 over the
# cluster network. UNPROVEN ON THE CLUSTER: tested on a PC only (tests/test_fleet_het.py: two process groups on localhost with
# different bind addresses and ports). The command-line-only shape (no "#SBATCH hetjob" line) has not yet been put to the
# scheduler: the first --test-only must name two nodes (the helper refuses an estimate with more than two components).
# Account, partitions, GPU requests and time limits are NOT in this file: submit ONLY with
#   bash slurm/delta_submit.sh gpuA100x4+gpuA40x4 <HH:MM:SS> [--dry-run] MODE=fleet_het_smoke|fleet_het_run VAR=VALUE...
# which gives both components on the command line (" : "), each --nodes=1 --ntasks=1 --exclusive --mem=0.
# Steps (operator: paper_icml/fleet_2026-12-03/RUN_STEPS_DELTA.md):
#   1. GUARD (exit 2, nothing started): for EACH component its account (DELTA_ACCOUNT, ending -gpu), its partition (component 0
#      DELTA_PARTITION, component 1 DELTA_PARTITION_1; no -preempt, no -interactive), its time limit (DELTA_TIME_LIMIT); MODE; two
#      components (SLURM_HET_SIZE). Values from SLURM_*_HET_GROUP_<n>, then scontrol (the line with HetJobOffset=<n>), then squeue.
#   2. srun --het-group=1 starts slurm/fleet_remote_engines.sh on component 1. It first opens a NETWORK PROBE on every engine port,
#      bound to FLEET_BIND_HOST_1 (default 0.0.0.0) and published under that node's address (FLEET_ADVERTISE_HOST_1, else its first
#      non-loopback IPv4 address).
#   3. REACHABILITY, before any engine starts and before any load: from this node, curl /health and /v1/models of every probe port
#      (FLEET_REACH_TIMEOUT_S, 60). A port that does not answer ends the job within minutes with ONE closing line that names the hosts
#      and ports; the records: net_check.tsv (per port: HTTP codes, tries), netinfo_0.txt / netinfo_1.txt (hostname, ip addr, ip route,
#      listening sockets of each node), probe_self_1.tsv (whether the probe answered on its own node, i.e. network vs listener).
#   4. When every port answered: component 1 starts its engines (fleet_het_smoke: the candidates of FLEET_POOL_LIST_1 until one passes
#      on all four cards, memory.free margin per card; fleet_het_run: FLEET_KV_TOKENS_1) while this node runs the fleet job of
#      slurm/fleet_common.sh (inventory, burn, its own four engines, margins) with FLEET_ENDPOINTS = the four remote engines. Before the
#      first load the job waits for component 1, checks again from here that every remote ENGINE answers, and records the hardware
#      string of each of the eight engines (fleet_engines_hw.tsv; the fleet block carries one per engine).
#   5. Every exit (end, failure, SIGTERM): this node's engines stop through the fleet job's own trap; the stop file tells component 1
#      to stop its engines (it also stops them on its own SIGTERM); srun is killed if component 1 has not answered in time.
# Shared folder of both components: $DELTA_WORK/results/delta_job_logs/<job id>-het-<time>/ (the job dir of component 0 is the usual
# <job id>-<time>/ next to it). Variables of component 1: FLEET_N_1, FLEET_NAMES_1 (default: the names after component 0's),
# FLEET_GPUS_1, FLEET_KV_TOKENS_1, FLEET_MEM_FRACTION_1, FLEET_PORT0_1, FLEET_POOL_LIST_1, FLEET_USABLE_MIB_1, FLEET_BIND_HOST_1,
# FLEET_ADVERTISE_HOST_1; FLEET_SRUN_EXTRA (extra srun words). The per-server values of the fleet block (FLEET_WEIGHTS,
# FLEET_ALL_MISS_TOKENS, FLEET_LAMBDA_REF, FLEET_N_CAP) list all eight engines, component 0's first.
# ======================================================================================================================

# ---- GUARD (before anything else runs; exit 2)
_fatal() { echo "FATAL: $*" >&2; exit 2; }
_secs() {   # [D-]HH:MM:SS | HH:MM:SS | MM:SS -> seconds, empty if unparsable
  echo "$1" | awk '{ t = $0; d = 0; if (t ~ /^[0-9]+-/) { split(t, a, "-"); d = a[1]; t = a[2] }
    n = split(t, p, ":"); if (t !~ /^[0-9:]+$/ || n < 2 || n > 3) exit; if (n == 2) { h = 0; m = p[1]; s = p[2] } else { h = p[1]; m = p[2]; s = p[3] }
    print d * 86400 + h * 3600 + m * 60 + s }'
}
_hval() {   # _hval OFFSET ENV_BASE SCONTROL_KEY: SLURM_<ENV_BASE>_HET_GROUP_<n>; for component 0 also SLURM_<ENV_BASE>; then scontrol
  local n="$1" v; eval "v=\${SLURM_$2_HET_GROUP_$n:-}"
  if [ -z "$v" ] && [ "$n" = "0" ]; then eval "v=\${SLURM_$2:-}"; fi
  if [ -z "$v" ] && [ -n "${SLURM_JOB_ID:-}" ] && command -v scontrol >/dev/null 2>&1; then
    v=$(scontrol show job "$SLURM_JOB_ID" -o 2>/dev/null | grep -E "(^| )HetJobOffset=$n( |\$)" | head -1 | tr ' ' '\n' | sed -n "s/^$3=//p" | head -1)
  fi
  echo "$v"
}
[ -n "${DELTA_ACCOUNT:-}" ] || _fatal "DELTA_ACCOUNT is not set: the job refuses to start without the GPU account"
case "$DELTA_ACCOUNT" in *-gpu) ;; *) _fatal "DELTA_ACCOUNT='$DELTA_ACCOUNT' does not end in -gpu: only the GPU account may be billed" ;; esac
case "${MODE:-}" in fleet_het_smoke|fleet_het_run) ;; *) _fatal "the heterogeneous job runs MODE=fleet_het_smoke|fleet_het_run, got '${MODE:-}'" ;; esac
[ -n "${DELTA_PARTITION:-}" ] || _fatal "DELTA_PARTITION (the partition of component 0) is not set"
[ -n "${DELTA_PARTITION_1:-}" ] || _fatal "DELTA_PARTITION_1 (the partition of component 1) is not set"
[ -n "${DELTA_TIME_LIMIT:-}" ] && [ -n "$(_secs "$DELTA_TIME_LIMIT")" ] || _fatal "DELTA_TIME_LIMIT is not set or not a time: give the same value as --time"
[ "${SLURM_HET_SIZE:-}" = "2" ] || _fatal "this is not a heterogeneous job of two components (SLURM_HET_SIZE='${SLURM_HET_SIZE:-}')"
for _n in 0 1; do
  _want=$([ "$_n" = 0 ] && echo "$DELTA_PARTITION" || echo "$DELTA_PARTITION_1")
  _acct=$(_hval "$_n" JOB_ACCOUNT Account); _part=$(_hval "$_n" JOB_PARTITION Partition); _lim=$(_hval "$_n" JOB_TIME_LIMIT_UNUSED TimeLimit)
  if [ -z "$_lim" ] && command -v squeue >/dev/null 2>&1 && [ -n "${SLURM_JOB_ID:-}" ]; then _lim=$(squeue -h -j "${SLURM_JOB_ID}+$_n" -o %l 2>/dev/null | head -1 | tr -d ' '); fi
  [ "$_acct" = "$DELTA_ACCOUNT" ] || _fatal "component $_n: the job's account is '$_acct', DELTA_ACCOUNT is '$DELTA_ACCOUNT'. SBATCH_* in env: $(env | grep '^SBATCH_' | tr '\n' ' ')"
  [ "$_part" = "$_want" ] || _fatal "component $_n: the job's partition is '$_part', the submission asked for '$_want'"
  case "$_part" in *-preempt|*-interactive) _fatal "component $_n: partition '$_part' is refused: the mixed fleet runs on whole non-preemptible nodes" ;; esac
  [ -n "$_lim" ] || _fatal "component $_n: the job's time limit cannot be read (scontrol, squeue)"
  [ "$(_secs "$_lim")" = "$(_secs "$DELTA_TIME_LIMIT")" ] || _fatal "component $_n: the job's time limit is '$_lim', DELTA_TIME_LIMIT is '$DELTA_TIME_LIMIT'"
done
unset -f _fatal _secs _hval; unset _n _want _acct _part _lim
# ---- end guard ---------------------------------------------------------------------------------------

set -u -o pipefail
REPO_DIR="${DELTA_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"; export REPO_DIR
: "${DELTA_WORK:=/work/nvme/bjup/trap}"
FLEET_SHARE="$DELTA_WORK/results/delta_job_logs/${SLURM_JOB_ID:-local}-het-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$FLEET_SHARE" || { echo "FATAL: cannot create $FLEET_SHARE" >&2; exit 2; }
export FLEET_SHARE FLEET_PROBE_FILE="$FLEET_SHARE/probe_1.txt" FLEET_GO_FILE="$FLEET_SHARE/go_1" FLEET_STOP_FILE="$FLEET_SHARE/stop" \
       FLEET_EP_FILE="$FLEET_SHARE/endpoints_1.tsv" FLEET_FAIL_FILE="$FLEET_SHARE/failed_1.txt" FLEET_STOPPED_FILE="$FLEET_SHARE/stopped_1.txt" \
       FLEET_DEAD_FILE="$FLEET_SHARE/dead_1.txt"
: "${FLEET_PROBE_WAIT_S:=900}"; : "${FLEET_REACH_TIMEOUT_S:=60}"; : "${FLEET_REMOTE_STOP_WAIT_S:=180}"; : "${FLEET_SRUN_EXTRA:=}"
export FLEET_PROBE_WAIT_S FLEET_REACH_TIMEOUT_S
het_log() { echo "[$(date +%H:%M:%S)] het: $*"; echo "$(date +%T) $*" >> "$FLEET_SHARE/het_events.log"; }
_ngpu() { echo "$1" | sed -n 's/^gpu[A-Za-z0-9]*x\([0-9][0-9]*\)$/\1/p'; }
: "${FLEET_N:=$(_ngpu "$DELTA_PARTITION")}"; : "${FLEET_N_1:=$(_ngpu "$DELTA_PARTITION_1")}"; export FLEET_N FLEET_N_1
case "$FLEET_N$FLEET_N_1" in ''|*[!0-9]*) echo "FATAL: the engine counts FLEET_N='$FLEET_N' FLEET_N_1='$FLEET_N_1' are not integers" >&2; exit 2 ;; esac
if [ -z "${FLEET_NAMES_1:-}" ]; then
  if [ -n "${FLEET_NAMES:-}" ]; then
    [ "$(echo "$FLEET_NAMES" | wc -w | tr -d ' ')" -eq $((FLEET_N + FLEET_N_1)) ] || { echo "FATAL: FLEET_NAMES must name all $((FLEET_N + FLEET_N_1)) engines, component 0's first" >&2; exit 2; }
    FLEET_NAMES_1=$(echo "$FLEET_NAMES" | tr -s ' ' '\n' | grep . | tail -n "$FLEET_N_1" | paste -sd' ' -)
  else
    FLEET_NAMES_1=""; _i=0; while [ "$_i" -lt "$FLEET_N_1" ]; do FLEET_NAMES_1="$FLEET_NAMES_1${FLEET_NAMES_1:+ }e$((FLEET_N + _i))"; _i=$((_i + 1)); done
  fi
fi
export FLEET_NAMES_1

HET_RC_DONE=0
het_closing() {   # het_closing RC STEP MESSAGE: the one closing line when the job ends before the fleet job ran
  local line="DELTA_JOB_END mode=$MODE job=${SLURM_JOB_ID:-none} status=failed finished=[] failed=[$2] exit=$1 last_step=$2 fatal=\"$3\""
  echo "$line"; echo "$line" > "$FLEET_SHARE/closing.txt"; HET_RC_DONE=1
}
het_stop() {   # the stop file, then wait for component 1 to say it stopped; srun is killed after FLEET_REMOTE_STOP_WAIT_S
  local t0; t0=$(date +%s)
  touch "$FLEET_STOP_FILE" 2>/dev/null
  [ -n "${HET_SRUN_PID:-}" ] || return 0
  while kill -0 "$HET_SRUN_PID" 2>/dev/null && [ ! -s "$FLEET_STOPPED_FILE" ] && [ $(( $(date +%s) - t0 )) -lt "${1:-$FLEET_REMOTE_STOP_WAIT_S}" ]; do sleep 2; done
  if kill -0 "$HET_SRUN_PID" 2>/dev/null; then sleep 3; kill "$HET_SRUN_PID" 2>/dev/null || true; fi
  wait "$HET_SRUN_PID" 2>/dev/null || true
  het_log "component 1: $(cat "$FLEET_STOPPED_FILE" 2>/dev/null || echo "no stop record (killed)")"
  HET_SRUN_PID=""
}
het_exit() { local rc=$?; trap - EXIT; het_stop "$([ "$rc" -eq 143 ] && echo 10 || echo "$FLEET_REMOTE_STOP_WAIT_S")"; exit "$rc"; }
trap 'het_exit' EXIT
# SIGTERM / SIGINT (scancel, the time limit): the fleet job of component 0 gets TERM and up to FLEET_TERM_WAIT_S (60) to run its
# own exit trap (closing line, run records, its engines stopped) BEFORE this script exits and the stop file goes to component 1.
# The bound must fit Slurm's KillWait between TERM and KILL (not read on Delta yet: UNPROVEN).
: "${FLEET_TERM_WAIT_S:=60}"
het_term() {
  trap '' TERM INT
  het_log "TERM/INT received; fleet job of component 0: ${HET_MAIN_PID:-not started}"
  if [ -n "${HET_MAIN_PID:-}" ] && kill -0 "$HET_MAIN_PID" 2>/dev/null; then
    kill -TERM "$HET_MAIN_PID" 2>/dev/null || true
    local t0; t0=$(date +%s)
    while kill -0 "$HET_MAIN_PID" 2>/dev/null && [ $(( $(date +%s) - t0 )) -lt "$FLEET_TERM_WAIT_S" ]; do sleep 1; done
    if kill -0 "$HET_MAIN_PID" 2>/dev/null; then het_log "fleet job of component 0 still running after ${FLEET_TERM_WAIT_S}s"
    else het_log "fleet job of component 0 ended after TERM"; fi
  fi
  exit 143
}
trap 'het_term' TERM INT

# ---- component 1: its engines, in the background for the whole job
het_log "component 0 on $(hostname) ($DELTA_PARTITION, $FLEET_N engines); component 1: $DELTA_PARTITION_1, $FLEET_N_1 engines ($FLEET_NAMES_1); shared folder $FLEET_SHARE"
srun --het-group=1 --nodes=1 --ntasks=1 --whole $FLEET_SRUN_EXTRA --export=ALL bash "$REPO_DIR/slurm/fleet_remote_engines.sh" \
    > "$FLEET_SHARE/component1.out" 2>&1 &
HET_SRUN_PID=$!

# ---- the network probe of component 1: reachable from here before any engine starts?
t0=$(date +%s)
while [ ! -s "$FLEET_PROBE_FILE" ]; do
  if [ -s "$FLEET_FAIL_FILE" ] || ! kill -0 "$HET_SRUN_PID" 2>/dev/null; then
    sleep 1
    het_closing 1 het_component1 "component 1 ended before its network probe was up: $(cat "$FLEET_FAIL_FILE" 2>/dev/null | tr '\n' ' ' | cut -c1-300)$(tail -n 3 "$FLEET_SHARE/component1.out" 2>/dev/null | tr '\n' ' ' | cut -c1-300) (see $FLEET_SHARE/component1.out)"
    exit 1
  fi
  if [ $(( $(date +%s) - t0 )) -ge "$FLEET_PROBE_WAIT_S" ]; then
    het_closing 1 het_component1 "no network probe from component 1 after ${FLEET_PROBE_WAIT_S}s (srun --het-group=1 may not have started; see $FLEET_SHARE/component1.out)"
    exit 1
  fi
  sleep 2
done
PROBE_EPS=$(sed -n 's/^endpoints //p' "$FLEET_PROBE_FILE" | head -1); NODE1=$(sed -n 's/^node //p' "$FLEET_PROBE_FILE" | head -1)
het_log "probe of component 1 ($NODE1) published at: $PROBE_EPS"
reach_rc=0
REACH_FAILED=$( ( source "$REPO_DIR/slurm/fleet_common.sh" > /dev/null 2>&1 || exit 99
                  fleet_net_info "$FLEET_SHARE/netinfo_0.txt"
                  fleet_reach_check "$FLEET_SHARE/net_check.tsv" probe $PROBE_EPS ) ) || reach_rc=$?
if [ "$reach_rc" -ne 0 ] || [ -z "$PROBE_EPS" ]; then
  answered=$(awk -F'\t' '$1 == "probe" && $9 == "answered" { printf "%s ", $3 }' "$FLEET_SHARE/net_check.tsv" 2>/dev/null)
  self=$(sed -n 's/^self_check_failed //p' "$FLEET_PROBE_FILE" | head -1)
  [ "$reach_rc" -ne 99 ] || REACH_FAILED="(the check could not run: slurm/fleet_common.sh did not load)"
  het_closing 1 het_reach "network: from $(hostname) the network probe of component 1 (node ${NODE1:-?}) does not answer /health and /v1/models on ${REACH_FAILED:-$PROBE_EPS} within ${FLEET_REACH_TIMEOUT_S}s; answered: ${answered:-none}; on component 1 itself the probe $([ "${self:--}" = "-" ] && echo "answered on every port" || echo "failed on $self"); no engine was started; records: $FLEET_SHARE/net_check.tsv netinfo_0.txt netinfo_1.txt probe_self_1.tsv"
  exit 1
fi
het_log "every probe port of component 1 answered from $(hostname): $PROBE_EPS"
touch "$FLEET_GO_FILE"

# ---- the fleet job of component 0, with the engines of component 1 as FLEET_ENDPOINTS
export FLEET_ENDPOINTS="$PROBE_EPS" FLEET_REMOTE_READY_FILE="$FLEET_EP_FILE" FLEET_REMOTE_FAIL_FILE="$FLEET_FAIL_FILE" \
       FLEET_REMOTE_DEAD_FILE="$FLEET_DEAD_FILE"
( source "$REPO_DIR/slurm/fleet_common.sh"; fleet_main ) &
HET_MAIN_PID=$!
rc=0; wait "$HET_MAIN_PID" || rc=$?
HET_MAIN_PID=""
exit "$rc"

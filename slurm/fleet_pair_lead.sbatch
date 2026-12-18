#!/usr/bin/env bash
#SBATCH --job-name=trap-fleet-pair-lead
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.out
#
# The node shape (nodes, ntasks, exclusive, mem, partition, GPUs, time) and the brake (--nice) are given ONLY on the command line by
# slurm/delta_submit.sh, as for the heterogeneous job.
# ======================================================================================================================
# The LEAD of the PAIR path of the mixed fleet (the first partition, e.g. a whole gpuA100x4 node): what component 0 of the heterogeneous
# job (slurm/fleet_hetjob.sbatch) does, with the engines of a PARTNER job (slurm/fleet_pair_partner.sbatch) that started on its own node.
# The two are ordinary jobs that meet at run time in the pair folder $DELTA_WORK/results/delta_job_logs/pair-<this job>/.
# UNPROVEN ON THE CLUSTER: tested on a PC only, with stand-ins for squeue, scontrol and sacct. How long a released whole-node lead still
# waits for a node, and the network path between the two nodes, have not been put to Delta.
# Submit ONLY with
#   bash slurm/delta_submit.sh gpuA100x4+gpuA40x4 <HH:MM:SS> [--dry-run] MODE=fleet_pair_smoke|fleet_pair_run VAR=VALUE...
# Steps:
#   1. GUARD (exit 2, nothing touched): account, partition (DELTA_PARTITION; no -preempt, no -interactive), time limit (DELTA_TIME_LIMIT),
#      MODE, SLURM_RESTART_COUNT unset or 0, the pair folder and its pair.txt naming this job as the lead,
#      FLEET_PAIR_EARLY_WAIT_S <= FLEET_PAIR_LEAD_SLACK_S - 240. Event lead_start (and started_braked when the nice still reads the brake).
#   2. FIND the partner (every FLEET_PAIR_FIND_POLL_S, at most FLEET_PAIR_EARLY_WAIT_S): current_partner.txt names a partner whose meeting
#      folder has probe_1.txt and no decided/, whose job is running, with at least this job's time left + 300 s. None: failed=[pair_meet]
#      reason=no_partner|partner_withdrew|partner_not_running|partner_time|no_probe, no engine started.
#   3. CLAIM: mkdir MEET/decided, decided/by_lead. Lost: failed=[pair_meet] reason=partner_withdrew.
#   4. FLEET_SHARE=MEET; the reach check of the heterogeneous job (netinfo_0.txt, net_check.tsv). Failed: failed:het_reach in by_lead, the
#      stop file, failed=[het_reach]. Else go in by_lead, go_1, event go.
#   5. A watcher of the partner job (every FLEET_PAIR_LEAD_POLL_S): ending (also an end state such as COMPLETED or NODE_FAIL) or GONE -> dead_1.txt (not when this job's stop file and then stopped_1.txt are in place), and failed_1.txt while there is no
#      endpoints_1.tsv (the files the fleet job of slurm/fleet_common.sh already acts on), event partner_dead.
#   6. fleet_main in a background subshell with FLEET_ENDPOINTS and the three FLEET_REMOTE_*_FILE as in slurm/fleet_hetjob.sbatch.
#   7. Every exit after the claim: the stop file, up to FLEET_REMOTE_STOP_WAIT_S for stopped_1.txt (not waited for once dead_1.txt says
#      the partner is dead), the watcher stopped (at most 2 s, then KILL; after fleet_main it watches on through this wait); the partner
#      is never cancelled. TERM: the stop file, TERM to fleet_main, the watcher stopped, at most FLEET_PAIR_TERM_S (12) in all for
#      fleet_main, then at most FLEET_PAIR_STOP_WAIT_TERM_S (8) for stopped_1.txt, exit 143 (built to end within 25 s); a TERM after
#      fleet_main has ended keeps fleet_main's result. The find loop bounds each cluster command by FLEET_PAIR_LOOP_CMD_T (6 s).
#   8. DELTA_PAIR_END role=lead ... in the job log, events.log and pair-<this job>/job-<this job>/closing.txt; pair_settings.txt next to
#      it. fleet_main ended with rc 0 while dead_1.txt holds a line: failed=[partner_dead] rc 1, the suspect runs named in the event
#      partner_dead_in_run. The lines of fleet_main keep saying fleet_het_* (the shared files are not changed).
# ======================================================================================================================

# ---- GUARD (before anything else runs; exit 2). The context values come from the job environment, falling back to scontrol.
_ctx() {   # _ctx ENV_VAR_NAME SCONTROL_KEY
  local v; eval "v=\${$1:-}"
  if [ -z "$v" ] && [ -n "${SLURM_JOB_ID:-}" ] && command -v scontrol >/dev/null 2>&1; then
    v=$(timeout 20 scontrol show job "$SLURM_JOB_ID" -o 2>/dev/null | tr ' ' '\n' | sed -n "s/^$2=//p" | head -1)
  fi
  echo "$v"
}
_secs() {   # [D-]HH:MM:SS | HH:MM:SS | MM:SS -> seconds, empty if unparsable
  echo "$1" | awk '{ t = $0; d = 0; if (t ~ /^[0-9]+-/) { split(t, a, "-"); d = a[1]; t = a[2] }
    n = split(t, p, ":"); if (t !~ /^[0-9:]+$/ || n < 2 || n > 3) exit; if (n == 2) { h = 0; m = p[1]; s = p[2] } else { h = p[1]; m = p[2]; s = p[3] }
    print d * 86400 + h * 3600 + m * 60 + s }'
}
_fatal() { echo "FATAL: $*" >&2; exit 2; }
[ -n "${DELTA_ACCOUNT:-}" ] || _fatal "DELTA_ACCOUNT is not set: the job refuses to start without the GPU account"
case "$DELTA_ACCOUNT" in *-gpu) ;; *) _fatal "DELTA_ACCOUNT='$DELTA_ACCOUNT' does not end in -gpu: only the GPU account may be billed" ;; esac
case "${MODE:-}" in fleet_pair_smoke|fleet_pair_run) ;; *) _fatal "the lead job runs MODE=fleet_pair_smoke|fleet_pair_run, got '${MODE:-}'" ;; esac
case "${SLURM_RESTART_COUNT:-0}" in 0) ;; *) _fatal "SLURM_RESTART_COUNT='${SLURM_RESTART_COUNT}': the lead job is never run again (--no-requeue)" ;; esac
[ -z "${FLEET_PAIR_ROLE:-}" ] || [ "$FLEET_PAIR_ROLE" = "lead" ] || _fatal "FLEET_PAIR_ROLE='$FLEET_PAIR_ROLE': this is the lead job"
[ -n "${SLURM_JOB_ID:-}" ] || _fatal "SLURM_JOB_ID is not set"
[ -n "${DELTA_PARTITION:-}" ] || _fatal "DELTA_PARTITION (the lead's partition) is not set"
[ "${FLEET_PAIR_LEAD_PARTITION:-$DELTA_PARTITION}" = "$DELTA_PARTITION" ] || _fatal "FLEET_PAIR_LEAD_PARTITION='$FLEET_PAIR_LEAD_PARTITION' is not DELTA_PARTITION='$DELTA_PARTITION'"
[ -n "${FLEET_PAIR_PARTNER_PARTITION:-${DELTA_PARTITION_1:-}}" ] || _fatal "FLEET_PAIR_PARTNER_PARTITION (the partner's partition) is not set"
_acct=$(_ctx SLURM_JOB_ACCOUNT Account); _part=$(_ctx SLURM_JOB_PARTITION Partition)
[ "$_acct" = "$DELTA_ACCOUNT" ] || _fatal "the job's account is '$_acct', DELTA_ACCOUNT is '$DELTA_ACCOUNT'. SBATCH_* in env: $(env | grep '^SBATCH_' | tr '\n' ' ')"
[ "$_part" = "$DELTA_PARTITION" ] || _fatal "the job's partition is '$_part', DELTA_PARTITION is '$DELTA_PARTITION'"
case "$_part" in *-preempt|*-interactive) _fatal "partition '$_part' is refused: the mixed fleet runs on whole non-preemptible nodes" ;; esac
[ -n "${DELTA_TIME_LIMIT:-}" ] && [ -n "$(_secs "$DELTA_TIME_LIMIT")" ] || _fatal "DELTA_TIME_LIMIT is not set or not a time: give the same value as --time"
_lim=$(_ctx SLURM_JOB_TIME_LIMIT_UNUSED TimeLimit)
if [ -z "$_lim" ] && command -v squeue >/dev/null 2>&1; then _lim=$(timeout 20 squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | head -1 | tr -d ' \r'); fi
[ -n "$_lim" ] || _fatal "the job's time limit cannot be read (scontrol, squeue)"
[ "$(_secs "$_lim")" = "$(_secs "$DELTA_TIME_LIMIT")" ] || _fatal "the job's time limit is '$_lim', DELTA_TIME_LIMIT is '$DELTA_TIME_LIMIT'"
_ew="${FLEET_PAIR_EARLY_WAIT_S:-300}"; _sl="${FLEET_PAIR_LEAD_SLACK_S:-600}"
case "$_ew$_sl" in ''|*[!0-9]*) _fatal "FLEET_PAIR_EARLY_WAIT_S='$_ew' and FLEET_PAIR_LEAD_SLACK_S='$_sl' must be whole seconds" ;; esac
[ "$_ew" -le $((_sl - 240)) ] || _fatal "FLEET_PAIR_EARLY_WAIT_S=$_ew is more than FLEET_PAIR_LEAD_SLACK_S - 240 = $((_sl - 240))"
_pt="${DELTA_WORK:-/work/nvme/bjup/trap}/results/delta_job_logs/pair-$SLURM_JOB_ID/pair.txt"
[ -f "$_pt" ] || _fatal "this job's pair folder has no pair.txt ($_pt)"
tr -d '\r' < "$_pt" | tr ' ' '\n' | grep -qx "lead_job=$SLURM_JOB_ID" || _fatal "$_pt does not name this job as lead_job=$SLURM_JOB_ID"
unset -f _ctx _secs _fatal; unset _acct _part _lim _ew _sl _pt
# ---- end guard ---------------------------------------------------------------------------------------

set -u -o pipefail
REPO_DIR="${DELTA_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"; export REPO_DIR
: "${DELTA_WORK:=/work/nvme/bjup/trap}"; export DELTA_WORK
: "${FLEET_PAIR_TERM_S:=12}"; : "${FLEET_REACH_TIMEOUT_S:=60}"; : "${FLEET_REMOTE_STOP_WAIT_S:=180}"
export FLEET_REACH_TIMEOUT_S
# shellcheck disable=SC1091
source "$REPO_DIR/slurm/fleet_pair_common.sh" || { echo "FATAL: cannot source slurm/fleet_pair_common.sh" >&2; exit 2; }
export FLEET_PAIR_MODE="$MODE"
PAIR_ROLE=lead; PAIR_LEAD_ID="$SLURM_JOB_ID"; PAIR_PARTNER_ID="-"; MEET="-"
PAIR=$(pair_folder "$PAIR_LEAD_ID"); CP_FILE="$PAIR/current_partner.txt"
LEAD_PART="$DELTA_PARTITION"; PARTNER_PART="${FLEET_PAIR_PARTNER_PARTITION:-${DELTA_PARTITION_1:-}}"
CLAIMED=0; MAIN_PID=""; WATCH_PID=""; PAIR_SLEEP_PID=""; PAIR_IN_TERM=0; FLEET_RC=""
pair_counts "$LEAD_PART" "$PARTNER_PART" || exit 2
export DELTA_PARTITION_1="$PARTNER_PART"
MODE=$(pair_het_mode "$FLEET_PAIR_MODE"); export MODE
own_nice=$(pair_nice_get "$PAIR_LEAD_ID" || echo unreadable)
pair_event lead_start "host=$(hostname) partitions=$LEAD_PART+$PARTNER_PART nice=$own_nice limit=$DELTA_TIME_LIMIT early_wait_s=$FLEET_PAIR_EARLY_WAIT_S"
[ "$own_nice" != "$FLEET_PAIR_BRAKE_NICE" ] || pair_loud started_braked "this job started with its nice still at the brake $FLEET_PAIR_BRAKE_NICE"
pair_settings_write "$PAIR/job-$PAIR_LEAD_ID" "$PAIR_LEAD_ID" "$PAIR_PARTNER_ID" "$MEET"

# ---- 7. the traps (before the claim: only the closing line)
lead_stop_watcher() {   # TERM to the watcher; at most 2 s (it may sit in a squeue under timeout), then KILL
  [ -n "$WATCH_PID" ] || return 0
  local n=0
  kill -TERM "$WATCH_PID" 2>/dev/null
  while kill -0 "$WATCH_PID" 2>/dev/null && [ "$n" -lt 4 ]; do sleep 0.5; n=$((n + 1)); done
  kill -0 "$WATCH_PID" 2>/dev/null && kill -KILL "$WATCH_PID" 2>/dev/null
  wait "$WATCH_PID" 2>/dev/null; WATCH_PID=""
}
lead_claimed() {   # CLAIMED, or this job's by_lead marker is in place (a TERM between the claim and CLAIMED=1)
  [ "$CLAIMED" = "1" ] && return 0
  [ "$MEET" != "-" ] && [ -n "${FLEET_STOP_FILE:-}" ] && grep -qs "^lead_job=$PAIR_LEAD_ID " "$MEET/decided/by_lead" && CLAIMED=1
}
lead_wait_stopped() {   # lead_wait_stopped N: up to N s for the partner's stopped_1.txt; at once when the partner is known dead
  local t1; t1=$(pair_now)
  while [ ! -s "$FLEET_STOPPED_FILE" ] && [ ! -s "$FLEET_DEAD_FILE" ] && [ $(( $(pair_now) - t1 )) -lt "$1" ]; do sleep 1; done
  pair_event partner_stopped "$(cat "$FLEET_STOPPED_FILE" 2>/dev/null || { [ -s "$FLEET_DEAD_FILE" ] && echo "no stopped_1.txt: the partner is dead (dead_1.txt)"; } || echo "no stopped_1.txt after ${1}s")"
}
lead_suspect_runs() {   # the runs with rc 0 that ended after (first dead_1.txt line - the time the watcher may take to see a death)
  local first win; first=$(head -1 "$FLEET_DEAD_FILE" 2>/dev/null | cut -d' ' -f1)
  win=$((300 + (FLEET_PAIR_GONE_READS + 1) * FLEET_PAIR_LEAD_POLL_S))
  awk -F'\t' -v f="$first" -v w="$win" 'function s(t, a) { if (split(t, a, ":") != 3) return -1; return a[1] * 3600 + a[2] * 60 + a[3] }
    NR > 1 && $2 == "0" && s($5) >= 0 && s(f) >= 0 && s($5) >= s(f) - w { printf "%s ", $1 }' "$(ls -d "${DELTA_RESULTS:-$DELTA_WORK/results}"/delta_job_logs/"$PAIR_LEAD_ID"-* 2>/dev/null | grep -v -- -het- | tail -1)/fleet_runs.tsv" 2>/dev/null
}
lead_final_close() {   # lead_final_close RC: the closing line once fleet_main has ended with RC; sets FINAL_RC. A run table that says ok while
                       # dead_1.txt holds a line (the partner or one of its engines died during the runs) is never reported as ok.
  FINAL_RC="$1"
  if [ "$1" = "0" ] && [ -s "$FLEET_DEAD_FILE" ]; then
    FINAL_RC=1
    pair_loud partner_dead_in_run "fleet_main ended with rc 0 but dead_1.txt reads: $(head -1 "$FLEET_DEAD_FILE" | cut -c1-200); runs with rc 0 that ended in or after the window of that death (treat them as failed): $(lead_suspect_runs || true)"
    pair_close 1 failed partner_dead; return 0
  fi
  case "$1" in 0) pair_close 0 ok "" ;; 143) pair_close 143 killed "" ;; *) pair_close "$1" failed fleet_job ;; esac
}
lead_term() {
  trap '' TERM INT
  local t1; t1=$(pair_now)
  PAIR_IN_TERM=1; pair_kill_sleep
  pair_event term "TERM/INT received; fleet job ${MAIN_PID:-not started}"
  if lead_claimed; then
    touch "$FLEET_STOP_FILE" 2>/dev/null
    [ -z "$MAIN_PID" ] || kill -TERM "$MAIN_PID" 2>/dev/null      # the fleet job first: the watcher may hold up to 2 s
    lead_stop_watcher
    if [ -n "$MAIN_PID" ] && kill -0 "$MAIN_PID" 2>/dev/null; then
      while kill -0 "$MAIN_PID" 2>/dev/null && [ $(( $(pair_now) - t1 )) -lt "$FLEET_PAIR_TERM_S" ]; do sleep 1; done
      if kill -0 "$MAIN_PID" 2>/dev/null; then pair_event term "the fleet job still runs after ${FLEET_PAIR_TERM_S}s"; else pair_event term "the fleet job ended after TERM"; fi
    fi
    lead_wait_stopped "$FLEET_PAIR_STOP_WAIT_TERM_S"
  fi
  # fleet_main had already ended (TERM came during the final wait for stopped_1.txt): its result stands, the TERM does not make it a kill
  if [ -n "$FLEET_RC" ]; then pair_event term "after the fleet job ended with rc=$FLEET_RC"; lead_final_close "$FLEET_RC"; exit "$FINAL_RC"; fi
  pair_close 143 killed ""
  exit 143
}
lead_exit() {
  local rc=$?
  trap - EXIT
  pair_kill_sleep
  if [ "$PAIR_IN_TERM" = "0" ] && lead_claimed; then
    lead_stop_watcher
    touch "$FLEET_STOP_FILE" 2>/dev/null
    lead_wait_stopped "$FLEET_REMOTE_STOP_WAIT_S"
  fi
  if [ "$rc" -eq 0 ]; then pair_close 0 ok ""; else pair_close "$rc" failed pair_error; fi
  exit "$rc"
}
trap 'lead_exit' EXIT
trap 'lead_term' TERM INT

# ---- 2. find the partner
lead_partner_state() {   # LPS = the partner's state, unknown retried FLEET_PAIR_UNKNOWN_READS times FLEET_PAIR_UNKNOWN_WAIT_S apart
  # (called in the main shell, not in $(...): its sleeps are pair_sleep, so a TERM is acted on at once, not after the retries)
  local n=1
  LPS=$(pair_job_state "$1")
  while [ "${LPS%%|*}" = "unknown" ] && [ "$n" -lt "$FLEET_PAIR_UNKNOWN_READS" ]; do pair_sleep "$FLEET_PAIR_UNKNOWN_WAIT_S"; LPS=$(pair_job_state "$1"); n=$((n + 1)); done
}
lead_candidate() {   # sets CAND_JOB CAND_MEET; return 0 when usable, else WHY_NOT is the reason
  local st rem own
  CAND_JOB=$(pair_kv "$CP_FILE" partner_job || true); CAND_MEET=$(pair_kv "$CP_FILE" meet || true)
  [ -n "$CAND_JOB" ] || { WHY_NOT=no_partner; return 1; }
  [ -n "$CAND_MEET" ] || CAND_MEET="$PAIR/meet-$CAND_JOB"
  [ -d "$CAND_MEET" ] && [ -s "$CAND_MEET/probe_1.txt" ] || { WHY_NOT=no_probe; return 1; }
  [ ! -e "$CAND_MEET/decided" ] || { WHY_NOT=partner_withdrew; return 1; }
  lead_partner_state "$CAND_JOB"; st="$LPS"
  [ "${st%%|*}" = "running" ] || { WHY_NOT=partner_not_running; pair_event partner_skip "job $CAND_JOB $st"; return 1; }
  rem=$(pair_remaining "$CAND_JOB"); own=$(pair_remaining "$PAIR_LEAD_ID")
  if [ -n "$rem" ] && [ -n "$own" ] && [ "$rem" -lt $((own + 300)) ]; then WHY_NOT=partner_time; pair_event partner_skip "job $CAND_JOB has ${rem}s left, this job ${own}s + 300"; return 1; fi
  return 0
}
t0=$(pair_now); WHY_NOT=no_partner
# each cluster command of this loop is bounded by FLEET_PAIR_LOOP_CMD_T (a TERM waits for the command in the foreground)
PAIR_CMD_T="$FLEET_PAIR_CMD_TIMEOUT_S"; [ "$FLEET_PAIR_LOOP_CMD_T" -ge "$PAIR_CMD_T" ] || PAIR_CMD_T="$FLEET_PAIR_LOOP_CMD_T"
until lead_candidate; do
  if [ $(( $(pair_now) - t0 )) -ge "$FLEET_PAIR_EARLY_WAIT_S" ]; then
    pair_event no_meeting "after ${FLEET_PAIR_EARLY_WAIT_S}s: $WHY_NOT; no engine was started"
    pair_close 1 failed pair_meet "$WHY_NOT"; exit 1
  fi
  pair_sleep "$FLEET_PAIR_FIND_POLL_S"
done
unset PAIR_CMD_T
PAIR_PARTNER_ID="$CAND_JOB"
pair_share_vars "$CAND_MEET"     # the file names first, so that a trap after the claim always has them
MEET="$CAND_MEET"

# ---- 3. the claim (a trap between the claim and CLAIMED=1 finds this job's by_lead marker: lead_claimed)
if ! pair_claim "$MEET" by_lead "lead_job=$PAIR_LEAD_ID host=$(hostname) time=$(pair_stamp)"; then
  pair_event claim_lost "partner $PAIR_PARTNER_ID decided first: $(pair_marker_wait "$MEET" || echo none)"
  pair_close 1 failed pair_meet partner_withdrew; exit 1
fi
CLAIMED=1
pair_event claim "partner $PAIR_PARTNER_ID meet $MEET"
pair_settings_write "$PAIR/job-$PAIR_LEAD_ID" "$PAIR_LEAD_ID" "$PAIR_PARTNER_ID" "$MEET"

# ---- 4. the reach check of slurm/fleet_hetjob.sbatch, in the same order with the same records
het_closing() {   # het_closing RC STEP MESSAGE: the het job's closing line when the job ends before the fleet job ran
  local line="DELTA_JOB_END mode=$MODE job=${SLURM_JOB_ID:-none} status=failed finished=[] failed=[$2] exit=$1 last_step=$2 fatal=\"$3\""
  echo "$line"; echo "$line" > "$FLEET_SHARE/closing.txt"
}
PROBE_EPS=$(sed -n 's/^endpoints //p' "$FLEET_PROBE_FILE" | head -1); NODE1=$(sed -n 's/^node //p' "$FLEET_PROBE_FILE" | head -1)
pair_event probe "partner $PAIR_PARTNER_ID ($NODE1) published at: $PROBE_EPS"
reach_rc=0
REACH_FAILED=$( ( source "$REPO_DIR/slurm/fleet_common.sh" > /dev/null 2>&1 || exit 99
                  fleet_net_info "$FLEET_SHARE/netinfo_0.txt"
                  fleet_reach_check "$FLEET_SHARE/net_check.tsv" probe $PROBE_EPS ) ) || reach_rc=$?
if [ "$reach_rc" -ne 0 ] || [ -z "$PROBE_EPS" ]; then
  answered=$(awk -F'\t' '$1 == "probe" && $9 == "answered" { printf "%s ", $3 }' "$FLEET_SHARE/net_check.tsv" 2>/dev/null)
  self=$(sed -n 's/^self_check_failed //p' "$FLEET_PROBE_FILE" | head -1)
  [ "$reach_rc" -ne 99 ] || REACH_FAILED="(the check could not run: slurm/fleet_common.sh did not load)"
  echo "failed:het_reach" >> "$MEET/decided/by_lead"
  touch "$FLEET_STOP_FILE"
  het_closing 1 het_reach "network: from $(hostname) the network probe of the partner (node ${NODE1:-?}) does not answer /health and /v1/models on ${REACH_FAILED:-$PROBE_EPS} within ${FLEET_REACH_TIMEOUT_S}s; answered: ${answered:-none}; on the partner itself the probe $([ "${self:--}" = "-" ] && echo "answered on every port" || echo "failed on $self"); no engine was started; records: $FLEET_SHARE/net_check.tsv netinfo_0.txt netinfo_1.txt probe_self_1.tsv"
  pair_event reach_failed "${REACH_FAILED:-$PROBE_EPS}"
  pair_close 1 failed het_reach; exit 1
fi
echo "go" >> "$MEET/decided/by_lead"
touch "$FLEET_GO_FILE"
pair_event go "every probe port of the partner answered from $(hostname): $PROBE_EPS"

# ---- 5. the watcher of the partner job
lead_watch() {   # runs in a background subshell
  trap 'pair_kill_sleep; exit 0' TERM
  trap - EXIT
  PS_LAST=""; PS_GONE_N=0; PS_DEAD=0
  while :; do
    pair_sleep "$FLEET_PAIR_LEAD_POLL_S"
    pair_observe "$PAIR_PARTNER_ID"
    if [ "$PS_CLASS" = "ending" ] || [ "$PS_DEAD" = "1" ]; then
      # a normal end only when this lead's stop file came first (after go only the lead writes it while it lives; the lead writes it
      # once fleet_main has ended) and the child has written stopped_1.txt. The child writes stopped_1.txt on every exit, also on a
      # TERM (a cancelled partner): without the stop file that is a death during the runs, so dead_1.txt.
      if [ -e "$FLEET_STOP_FILE" ] && [ -s "$FLEET_STOPPED_FILE" ]; then pair_event partner_ended "job $PAIR_PARTNER_ID $PS_LINE after the stop file and stopped_1.txt"; exit 0; fi
      echo "$(date +%T) the partner job $PAIR_PARTNER_ID is ${PS_CLASS} ($PS_LINE): its engines are gone" >> "$FLEET_DEAD_FILE"
      if [ ! -e "$FLEET_EP_FILE" ]; then
        echo "partner job $PAIR_PARTNER_ID ended (${PS_LINE}) before its engines were up" > "$FLEET_FAIL_FILE.tmp" && mv -f "$FLEET_FAIL_FILE.tmp" "$FLEET_FAIL_FILE"
      fi
      pair_loud partner_dead "job $PAIR_PARTNER_ID $PS_LINE; dead_1.txt written$([ -e "$FLEET_EP_FILE" ] || echo ", failed_1.txt written")"
      exit 0
    fi
  done
}
lead_watch &
WATCH_PID=$!

# ---- 6. the fleet job, with the partner's engines as FLEET_ENDPOINTS
export FLEET_ENDPOINTS="$PROBE_EPS" FLEET_REMOTE_READY_FILE="$FLEET_EP_FILE" FLEET_REMOTE_FAIL_FILE="$FLEET_FAIL_FILE" \
       FLEET_REMOTE_DEAD_FILE="$FLEET_DEAD_FILE"
( trap - EXIT TERM INT; source "$REPO_DIR/slurm/fleet_common.sh"; fleet_main ) &
MAIN_PID=$!
rc=0; wait "$MAIN_PID" || rc=$?
FLEET_RC="$rc"; MAIN_PID=""
pair_event fleet_end "fleet job rc=$rc (its own closing line: DELTA_JOB_END mode=$MODE)"
# the watcher stays on through the wait for stopped_1.txt: a partner that died during the last run is then still seen (dead_1.txt)
touch "$FLEET_STOP_FILE"
lead_wait_stopped "$FLEET_REMOTE_STOP_WAIT_S"
lead_stop_watcher
trap - EXIT
lead_final_close "$rc"
exit "$FINAL_RC"

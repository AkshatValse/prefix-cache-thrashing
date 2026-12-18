#!/usr/bin/env bash
#SBATCH --job-name=trap-fleet-pair-partner
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.out
#
# The node shape (nodes, ntasks, exclusive, mem, partition, GPUs, time, the --comment=pair-<lead> mark) is given ONLY on the command line
# by slurm/delta_submit.sh, as for the heterogeneous job.
# ======================================================================================================================
# The PARTNER of the PAIR path of the mixed fleet (the second partition, e.g. a whole gpuA40x4 node): the engines that the heterogeneous
# job's component 1 runs, started here by slurm/fleet_remote_engines.sh, unchanged. The LEAD (slurm/fleet_pair_lead.sbatch, the first
# partition) is submitted first with a large --nice (the brake: it stays eligible, its age grows); this job starts first by design,
# publishes its network probe, lowers the lead's nice to 0 and waits for the lead to claim the meeting.
# UNPROVEN ON THE CLUSTER: tested on a PC only, with stand-ins for squeue, scontrol and sacct. A change of nice from inside a job on a
# compute node has not been put to Delta.
# Submit ONLY with
#   bash slurm/delta_submit.sh gpuA100x4+gpuA40x4 <lead HH:MM:SS> [--dry-run] MODE=fleet_pair_smoke|fleet_pair_run VAR=VALUE...
# Steps:
#   1. GUARD (exit 2, nothing touched, no trap): account, partition (DELTA_PARTITION; no -preempt, no -interactive), time limit
#      (DELTA_TIME_LIMIT), MODE, SLURM_RESTART_COUNT unset or 0, FLEET_PAIR_LEAD_JOB, the pair folder and its pair.txt naming that lead.
#      The wait clock (FLEET_PAIR_WAIT_S) runs from the end of the guard.
#   2. BUSY: current_partner.txt names another partner whose job is alive and that has not withdrawn: failed=[pair_busy], exit 1.
#   3. The lead's state (retried while unknown, FLEET_PAIR_START_RETRY_S): gone: failed=[pair_lead_gone]; held: failed=[pair_lead_held];
#      pending: the normal case; started already: on, without a release.
#   4. One EXIT trap and one TERM trap; the meeting folder MEET=pair-<lead>/meet-<this job>/ (the FLEET_SHARE of the heterogeneous job);
#      slurm/fleet_remote_engines.sh in the background (its output also in MEET/component1.out).
#   5. Probe published: current_partner.txt (by rename), then the release of the lead (scontrol update Nice=0, read back), retried at
#      every poll while the lead is pending and the release has not succeeded; after FLEET_PAIR_RELEASE_TRIES (10) refused releases
#      (a read-back that is a number, not 0) this job withdraws: failed=[pair_release_failed].
#   6. Watchdog every FLEET_PAIR_POLL_S. Before decided/by_lead: current_partner.txt names another partner whose meeting the lead
#      claimed (withdraw superseded, no brake touched), a held lead, a GONE lead, or the wait used up (with FLEET_PAIR_GRACE_S
#      more for a lead that is starting or running, or whose state cannot be read) withdraw. After by_lead (or a decided/ that never got
#      a marker): a GONE lead (an ending read counts as a gone read here) without a stop file: the stop file, event lead_died.
#      Every cluster command of the main shell is bounded by FLEET_PAIR_LOOP_CMD_T (6 s): a TERM waits for a foreground command.
#   7. Withdraw = win mkdir MEET/decided, write decided/by_partner, the brake set again on a pending or held lead, the stop file.
#      A lost claim means the meeting is on: this job keeps serving.
#   8. TERM: TERM to the child, withdraw(term) when nothing is decided (cluster commands under timeout 8), or the brake and stop file
#      of a withdrawal this job had won when the TERM came, at most FLEET_PAIR_TERM_S for the child, exit 143 (built to end within 15 s).
#   9. DELTA_PAIR_END role=partner ... in the job log, events.log and pair-<lead>/job-<this job>/closing.txt; pair_settings.txt next to it.
#      After the claim: served rc 0 only when by_lead ends in go, the lead did not die (stop file written here) and the child ended 0;
#      else failed=[pair_lead_<reason of failed:...>], [pair_lead_died] (rc 1, or the child's) or [pair_child_rc].
# ======================================================================================================================

# ---- GUARD (before anything else runs; exit 2; no trap, nothing touched)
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
case "${MODE:-}" in fleet_pair_smoke|fleet_pair_run) ;; *) _fatal "the partner job runs MODE=fleet_pair_smoke|fleet_pair_run, got '${MODE:-}'" ;; esac
case "${SLURM_RESTART_COUNT:-0}" in 0) ;; *) _fatal "SLURM_RESTART_COUNT='${SLURM_RESTART_COUNT}': the partner job is never run again (--no-requeue)" ;; esac
[ -z "${FLEET_PAIR_ROLE:-}" ] || [ "$FLEET_PAIR_ROLE" = "partner" ] || _fatal "FLEET_PAIR_ROLE='$FLEET_PAIR_ROLE': this is the partner job"
case "${FLEET_PAIR_LEAD_JOB:-}" in ''|*[!0-9]*) _fatal "FLEET_PAIR_LEAD_JOB='${FLEET_PAIR_LEAD_JOB:-}' is not a job id" ;; esac
[ -n "${DELTA_PARTITION:-}" ] || _fatal "DELTA_PARTITION (the partner's partition) is not set"
[ -n "${FLEET_PAIR_LEAD_PARTITION:-}" ] || _fatal "FLEET_PAIR_LEAD_PARTITION is not set"
[ "${FLEET_PAIR_PARTNER_PARTITION:-$DELTA_PARTITION}" = "$DELTA_PARTITION" ] || _fatal "FLEET_PAIR_PARTNER_PARTITION='$FLEET_PAIR_PARTNER_PARTITION' is not DELTA_PARTITION='$DELTA_PARTITION'"
_acct=$(_ctx SLURM_JOB_ACCOUNT Account); _part=$(_ctx SLURM_JOB_PARTITION Partition)
[ "$_acct" = "$DELTA_ACCOUNT" ] || _fatal "the job's account is '$_acct', DELTA_ACCOUNT is '$DELTA_ACCOUNT'. SBATCH_* in env: $(env | grep '^SBATCH_' | tr '\n' ' ')"
[ "$_part" = "$DELTA_PARTITION" ] || _fatal "the job's partition is '$_part', DELTA_PARTITION is '$DELTA_PARTITION'"
case "$_part" in *-preempt|*-interactive) _fatal "partition '$_part' is refused: the mixed fleet runs on whole non-preemptible nodes" ;; esac
[ -n "${DELTA_TIME_LIMIT:-}" ] && [ -n "$(_secs "$DELTA_TIME_LIMIT")" ] || _fatal "DELTA_TIME_LIMIT is not set or not a time: give the same value as --time"
_lim=$(_ctx SLURM_JOB_TIME_LIMIT_UNUSED TimeLimit)
if [ -z "$_lim" ] && command -v squeue >/dev/null 2>&1 && [ -n "${SLURM_JOB_ID:-}" ]; then _lim=$(timeout 20 squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | head -1 | tr -d ' \r'); fi
[ -n "$_lim" ] || _fatal "the job's time limit cannot be read (scontrol, squeue)"
[ "$(_secs "$_lim")" = "$(_secs "$DELTA_TIME_LIMIT")" ] || _fatal "the job's time limit is '$_lim', DELTA_TIME_LIMIT is '$DELTA_TIME_LIMIT'"
_pt="${DELTA_WORK:-/work/nvme/bjup/trap}/results/delta_job_logs/pair-$FLEET_PAIR_LEAD_JOB/pair.txt"
[ -f "$_pt" ] || _fatal "the pair folder of lead $FLEET_PAIR_LEAD_JOB has no pair.txt ($_pt)"
tr -d '\r' < "$_pt" | tr ' ' '\n' | grep -qx "lead_job=$FLEET_PAIR_LEAD_JOB" || _fatal "$_pt does not name lead_job=$FLEET_PAIR_LEAD_JOB"
unset -f _ctx _secs _fatal; unset _acct _part _lim _pt
# ---- end guard ---------------------------------------------------------------------------------------

PAIR_START=$(date +%s)
set -u -o pipefail
REPO_DIR="${DELTA_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"; export REPO_DIR
: "${DELTA_WORK:=/work/nvme/bjup/trap}"; export DELTA_WORK
: "${FLEET_PAIR_TERM_S:=10}"
# shellcheck disable=SC1091
source "$REPO_DIR/slurm/fleet_pair_common.sh" || { echo "FATAL: cannot source slurm/fleet_pair_common.sh" >&2; exit 2; }
export FLEET_PAIR_MODE="$MODE"
# every cluster command of the main shell is bounded by FLEET_PAIR_LOOP_CMD_T (a TERM waits for the command in the foreground)
PAIR_CMD_T="$FLEET_PAIR_CMD_TIMEOUT_S"; [ "$FLEET_PAIR_LOOP_CMD_T" -ge "$PAIR_CMD_T" ] || PAIR_CMD_T="$FLEET_PAIR_LOOP_CMD_T"
PAIR_ROLE=partner; PAIR_LEAD_ID="$FLEET_PAIR_LEAD_JOB"; PAIR_PARTNER_ID="${SLURM_JOB_ID:-none}"
PAIR=$(pair_folder "$PAIR_LEAD_ID"); MEET="$PAIR/meet-$PAIR_PARTNER_ID"; CP_FILE="$PAIR/current_partner.txt"
LEAD_PART="$FLEET_PAIR_LEAD_PARTITION"; PARTNER_PART="$DELTA_PARTITION"
CHILD_PID=""; PUBLISHED=0; RELEASED=0; PAIR_IN_TERM=0; PAIR_SLEEP_PID=""; REL_FAILS=0; WITHDRAWING=""; WITHDRAWN=""; STOP_BY_ME=0
pair_event partner_start "host=$(hostname) lead=$PAIR_LEAD_ID partitions=$LEAD_PART+$PARTNER_PART wait_s=$FLEET_PAIR_WAIT_S grace_s=$FLEET_PAIR_GRACE_S limit=$DELTA_TIME_LIMIT"
pair_settings_write "$PAIR/job-$PAIR_PARTNER_ID" "$PAIR_LEAD_ID" "$PAIR_PARTNER_ID" "$MEET"

# ---- 2. busy: another partner that is alive and has not withdrawn
other=$(pair_kv "$CP_FILE" partner_job || true); other_meet=$(pair_kv "$CP_FILE" meet || true)
if [ -n "$other" ] && [ "$other" != "$PAIR_PARTNER_ID" ]; then
  other_state=$(pair_job_state "$other")
  if [ "${other_state%%|*}" != "gone" ] && [ ! -e "${other_meet:-$PAIR/meet-$other}/decided/by_partner" ]; then
    pair_event busy "partner $other ($other_state) holds the meeting ${other_meet:-?}; the lead is not touched"
    MEET="-"; pair_close 1 failed pair_busy; exit 1
  fi
  pair_event busy_check "earlier partner $other: $other_state; it is not in the way"
fi

# ---- 3. the lead's state at the start
t0=$(pair_now)
while :; do
  pair_observe "$PAIR_LEAD_ID"
  case "$PS_CLASS" in
    unknown)
      if [ $(( $(pair_now) - t0 )) -ge "$FLEET_PAIR_START_RETRY_S" ]; then pair_loud lead_unknown "the lead's state is unknown after ${FLEET_PAIR_START_RETRY_S}s; going on without a release, the watchdog decides"; break; fi ;;
    gone) if [ "$PS_DEAD" = "1" ]; then MEET="-"; pair_close 1 failed pair_lead_gone; exit 1; fi ;;
    held) pair_event lead_held "$PS_LINE"; MEET="-"; pair_close 1 failed pair_lead_held; exit 1 ;;
    *) break ;;
  esac
  pair_sleep "$FLEET_PAIR_POLL_S"
done
pair_event lead_at_start "class|state|reason|priority=$PS_LINE"

# ---- 4. the meeting folder, the settings of fleet_remote_engines.sh as component 1 of the heterogeneous job gets them
mkdir -p "$MEET" || { MEET="-"; pair_close 1 failed pair_error; exit 1; }
pair_share_vars "$MEET"
pair_counts "$LEAD_PART" "$PARTNER_PART" || { pair_close 1 failed pair_error; exit 1; }
rem_wait=$(( FLEET_PAIR_WAIT_S - ($(pair_now) - PAIR_START) )); [ "$rem_wait" -ge 0 ] || rem_wait=0
export FLEET_PROBE_WAIT_S=$((rem_wait + FLEET_PAIR_GRACE_S + 300))
export DELTA_PARTITION_1="$PARTNER_PART"
MODE=$(pair_het_mode "$FLEET_PAIR_MODE"); export MODE
pair_settings_write "$PAIR/job-$PAIR_PARTNER_ID" "$PAIR_LEAD_ID" "$PAIR_PARTNER_ID" "$MEET"

partner_child_end() {   # partner_child_end N: the child ends by itself (stop file) within N s, else TERM
  local t1; t1=$(pair_now)
  [ -n "$CHILD_PID" ] || return 0
  while kill -0 "$CHILD_PID" 2>/dev/null && [ $(( $(pair_now) - t1 )) -lt "$1" ]; do sleep 1; done
  if kill -0 "$CHILD_PID" 2>/dev/null; then kill -TERM "$CHILD_PID" 2>/dev/null; pair_event child_term "the child did not end within ${1}s"; fi
}
partner_withdraw() {   # partner_withdraw REASON: return 0 when this job won decided/ (by_partner written, brake set again, stop file)
  if ! pair_claim "$MEET" by_partner "reason=$1 partner_job=$PAIR_PARTNER_ID host=$(hostname) time=$(pair_stamp)"; then
    local m; m=$(pair_marker_wait "$MEET" || true)
    pair_event claim_lost "reason=$1 marker=${m:-none}: the meeting is on; serving on"
    return 1
  fi
  WITHDRAWING="$1"      # by_partner is this job's: a TERM from here on finishes the brake and the stop file (partner_term)
  pair_event withdraw "reason=$1"
  partner_rebrake_and_stop "$1"
  WITHDRAWING=""; WITHDRAWN="$1"
  return 0
}
partner_rebrake_and_stop() {   # partner_rebrake_and_stop REASON: after a won withdrawal, the brake set again on a pending or held lead, the stop file
  local st got
  if [ "$1" = "superseded" ]; then pair_event rebrake_skipped "another partner's meeting was claimed by the lead"; touch "$FLEET_STOP_FILE"; return 0; fi
  st=$(pair_job_state "$PAIR_LEAD_ID")
  case "${st%%|*}" in
    pending|held)
      if [ "$(pair_nice_get "$PAIR_LEAD_ID" || true)" = "$FLEET_PAIR_BRAKE_NICE" ]; then pair_event rebrake_ok "lead $st: its nice already reads the brake $FLEET_PAIR_BRAKE_NICE"
      elif got=$(pair_nice_set "$PAIR_LEAD_ID" "$FLEET_PAIR_BRAKE_NICE"); then pair_event rebrake_ok "lead $st nice=$got"
      else pair_loud rebrake_failed "lead $PAIR_LEAD_ID ($st): the brake $FLEET_PAIR_BRAKE_NICE did not read back (read ${got:-nothing}); brake it by hand: bash slurm/fleet_pair_ctl.sh brake $PAIR_LEAD_ID"; fi ;;
    unknown) pair_loud rebrake_unknown "lead $PAIR_LEAD_ID: its state could not be read, so the brake was not set again; if it is pending, brake it by hand: bash slurm/fleet_pair_ctl.sh brake $PAIR_LEAD_ID" ;;
    *) pair_event rebrake_skipped "lead $st" ;;
  esac
  touch "$FLEET_STOP_FILE"
  return 0
}
withdraw_and_end() {   # withdraw_and_end REASON: a won withdrawal ends the job (exit 1); a lost one returns
  partner_withdraw "$1" || return 0
  partner_child_end "$FLEET_PAIR_TERM_S"
  pair_close 1 failed "pair_$1"; exit 1
}
partner_publish() {
  { echo "partner_job=$PAIR_PARTNER_ID"; echo "host=$(hostname)"; echo "meet=$MEET"; echo "time=$(pair_stamp)"; } > "$PAIR/.current_partner.$PAIR_PARTNER_ID.tmp" \
    && mv -f "$PAIR/.current_partner.$PAIR_PARTNER_ID.tmp" "$CP_FILE"
  PUBLISHED=1
  pair_event published "probe $(sed -n 's/^endpoints //p' "$FLEET_PROBE_FILE" | head -1); meet $MEET"
}
partner_try_release() {   # while the lead is pending and no release has read back 0
  [ "$PUBLISHED" = "1" ] && [ "$RELEASED" = "0" ] && [ "$PS_CLASS" = "pending" ] || return 0
  local n got; n=$(pair_nice_get "$PAIR_LEAD_ID" || echo unreadable)
  if [ "$n" = "0" ]; then RELEASED=1; pair_event release_ok "the lead's nice already reads 0"; return 0; fi
  if got=$(pair_nice_set "$PAIR_LEAD_ID" 0); then RELEASED=1; REL_FAILS=0; pair_event release_ok "nice $n -> $got"
  else
    # a read-back that is a number other than 0 is a refused release; an unreadable one is not counted (unknown never acts)
    case "$got" in ''|unreadable|*[!0-9-]*) ;; *) REL_FAILS=$((REL_FAILS + 1)) ;; esac
    pair_loud release_failed "lead $PAIR_LEAD_ID: nice $n, after the update ${got:-unreadable} (refused $REL_FAILS of $FLEET_PAIR_RELEASE_TRIES in a row); retried at the next poll (by hand: bash slurm/fleet_pair_ctl.sh release $PAIR_LEAD_ID)"
  fi
}

# ---- 8. the traps
partner_term() {
  trap '' TERM INT
  local t1; t1=$(pair_now)
  PAIR_IN_TERM=1; PAIR_CMD_T=8; PAIR_DEADLINE=$((t1 + 13)); FLEET_PAIR_MARKER_WAIT_S=2
  pair_kill_sleep
  pair_event term "TERM/INT received; child ${CHILD_PID:-none}"
  [ -z "$CHILD_PID" ] || kill -TERM "$CHILD_PID" 2>/dev/null
  local tag=""; [ -z "$WITHDRAWN" ] || tag="pair_$WITHDRAWN"
  if [ -n "$WITHDRAWING" ]; then
    # TERM inside a withdrawal this job had already won: finish its brake and stop file (the cluster commands under timeout 8)
    tag="pair_$WITHDRAWING"; pair_event term "inside the withdrawal ($WITHDRAWING): the brake and the stop file are finished"
    partner_rebrake_and_stop "$WITHDRAWING"; WITHDRAWING=""
  elif [ ! -d "$MEET/decided" ]; then partner_withdraw term && tag=pair_term; fi
  while [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null && [ $(( $(pair_now) - t1 )) -lt "$FLEET_PAIR_TERM_S" ]; do sleep 1; done
  if [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null; then pair_event term "the child still runs after ${FLEET_PAIR_TERM_S}s"; fi
  pair_close 143 killed "$tag"
  exit 143
}
partner_exit() {
  local rc=$? rc2=0
  trap - EXIT
  pair_kill_sleep
  if [ "$PAIR_CLOSED" = "0" ] && [ "$PAIR_IN_TERM" = "0" ]; then
    if [ ! -d "$MEET/decided" ]; then
      local why=error; { [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null; } || why=child_exit
      if partner_withdraw "$why"; then partner_child_end "$FLEET_PAIR_TERM_S"; pair_close 1 failed "pair_$why"; exit 1; fi
    fi
    # the meeting is on (by_lead): no brake is touched; the exit status is the child's, or 1 for a meeting that failed
    if [ -n "$CHILD_PID" ]; then wait "$CHILD_PID" 2>/dev/null || rc2=$?; rc="$rc2"; fi
    partner_meeting_close "$rc"; rc="$CLOSE_RC"
  fi
  exit "$rc"
}
partner_meeting_close() {   # partner_meeting_close CHILD_RC: the closing line after the lead's claim; sets CLOSE_RC. served rc 0 only
                            # when the lead's marker ends in go, this job did not have to write the stop file, and the child ended with 0
  local last; last=$(tail -n 1 "$MEET/decided/by_lead" 2>/dev/null | tr -d '\r')
  CLOSE_RC="$1"; [ "$CLOSE_RC" -ne 0 ] || CLOSE_RC=1
  case "$last" in
    failed:*) pair_close "$CLOSE_RC" failed "pair_lead_${last#failed:}" ;;
    *) if [ "$STOP_BY_ME" = "1" ]; then pair_close "$CLOSE_RC" failed pair_lead_died
       elif [ "$1" -eq 0 ]; then CLOSE_RC=0; pair_close 0 served ""
       else pair_close "$1" failed pair_child_rc; fi ;;
  esac
}
trap 'partner_exit' EXIT
trap 'partner_term' TERM INT

pair_event child_start "bash slurm/fleet_remote_engines.sh (MODE=$MODE, FLEET_N_1=$FLEET_N_1, names $FLEET_NAMES_1, FLEET_PROBE_WAIT_S=$FLEET_PROBE_WAIT_S)"
bash "$REPO_DIR/slurm/fleet_remote_engines.sh" > >(tee -a "$MEET/component1.out") 2>&1 &
CHILD_PID=$!

# ---- 5. the probe, then the pointer and the release
while [ ! -s "$FLEET_PROBE_FILE" ]; do
  kill -0 "$CHILD_PID" 2>/dev/null || break
  [ $(( $(pair_now) - PAIR_START )) -lt "$FLEET_PAIR_WAIT_S" ] || withdraw_and_end wait_out
  pair_sleep "$FLEET_PAIR_PROBE_POLL_S"
done
if [ -s "$FLEET_PROBE_FILE" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
  partner_publish
  pair_observe "$PAIR_LEAD_ID"
  partner_try_release
fi

# ---- 6. the watchdog
while kill -0 "$CHILD_PID" 2>/dev/null; do
  pair_sleep "$FLEET_PAIR_POLL_S"
  kill -0 "$CHILD_PID" 2>/dev/null || break
  [ ! -d "$MEET/decided" ] || PS_ENDING_IS_GONE=1      # after the claim an ending lead counts toward GONE (4a reads)
  pair_observe "$PAIR_LEAD_ID"
  if [ ! -d "$MEET/decided" ]; then
    cp_job=$(pair_kv "$CP_FILE" partner_job || true); cp_meet=$(pair_kv "$CP_FILE" meet || true)
    if [ -n "$cp_job" ] && [ "$cp_job" != "$PAIR_PARTNER_ID" ] && [ -e "${cp_meet:-$PAIR/meet-$cp_job}/decided/by_lead" ]; then
      pair_event superseded "the lead claimed the meeting of partner $cp_job"; withdraw_and_end superseded
    fi
    if [ "$PS_CLASS" = "held" ]; then withdraw_and_end lead_held
    elif [ "$PS_DEAD" = "1" ]; then withdraw_and_end lead_gone
    else
      partner_try_release
      if [ "$REL_FAILS" -ge "$FLEET_PAIR_RELEASE_TRIES" ] && [ "$PS_CLASS" = "pending" ]; then
        pair_loud release_gave_up "the release of lead $PAIR_LEAD_ID was refused $REL_FAILS polls in a row; this job withdraws (the lead stays braked); release by hand and submit a new partner: bash slurm/fleet_pair_ctl.sh status $PAIR_LEAD_ID"
        withdraw_and_end release_failed
      fi
      el=$(( $(pair_now) - PAIR_START ))
      if [ "$el" -ge "$FLEET_PAIR_WAIT_S" ]; then
        case "$PS_CLASS" in
          # an unknown state never acts: it gets the grace of a lead that may have started
          starting|running|unknown) [ "$el" -lt $((FLEET_PAIR_WAIT_S + FLEET_PAIR_GRACE_S)) ] || withdraw_and_end wait_out ;;
          *) withdraw_and_end wait_out ;;
        esac
      fi
    fi
  elif [ ! -e "$MEET/decided/by_partner" ] && [ "$PS_DEAD" = "1" ] && [ ! -e "$FLEET_STOP_FILE" ]; then
    # by_lead, or decided/ without a marker (a lead that died between its mkdir and its marker): the lead is GONE, the run is over
    touch "$FLEET_STOP_FILE"; STOP_BY_ME=1; pair_loud lead_died "lead $PAIR_LEAD_ID is gone without a stop file ($( [ -e "$MEET/decided/by_lead" ] && echo "decided/by_lead" || echo "decided/ without a marker")); the stop file is written"
  fi
done

# ---- the child has ended: after by_lead its status is this job's; before any decision it is a withdrawal (child_exit)
CHILD_RC=0; wait "$CHILD_PID" 2>/dev/null || CHILD_RC=$?
CHILD_PID=""
pair_event child_end "rc=$CHILD_RC"
if [ ! -d "$MEET/decided" ]; then withdraw_and_end child_exit; fi
marker=$(pair_marker_wait "$MEET" || true)
if [ "$marker" = "by_lead" ]; then
  partner_meeting_close "$CHILD_RC"
  exit "$CLOSE_RC"
fi
pair_close 1 failed pair_error decided_without_marker; exit 1

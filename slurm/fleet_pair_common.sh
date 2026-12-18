#!/usr/bin/env bash
# Shared functions of the PAIR path of the mixed fleet (sourced, defines functions and defaults only):
#   slurm/fleet_pair_lead.sbatch, slurm/fleet_pair_partner.sbatch, slurm/fleet_pair_ctl.sh and the pair path of slurm/delta_submit.sh.
# UNPROVEN ON THE CLUSTER: tested on a PC only, with stand-ins for squeue, scontrol, sacct and sbatch.
# The two jobs of a pair (the LEAD on the first partition, the PARTNER on the second) are ordinary jobs that meet at run time through
# files in the pair folder $DELTA_WORK/results/delta_job_logs/pair-<lead job id>/:
#   pair.txt (key=value, written by the helper), events.log (one line per event: time|job|role|host|event|details),
#   current_partner.txt (key=value, written by a partner by rename), meet-<partner job id>/ (the FLEET_SHARE of that meeting, with
#   the file names of the heterogeneous job, plus decided/: the ONE atomic decision of the meeting, by mkdir).
# Cluster commands used here, each under `timeout`: squeue -h -u <user> -o '%i|%T|%r|%Q' (the state of a job), squeue -h -j <id> -o %L
# (time left), scontrol show job <id> -o (Nice=, JobName=, UserId=), scontrol update JobId=<id> Nice=<n>, sacct -j <id> -X -n -o State.

# ---- waits and limits (tests set them small)
: "${FLEET_PAIR_BRAKE_NICE:=100000}"; : "${FLEET_PAIR_WAIT_S:=86400}"; : "${FLEET_PAIR_GRACE_S:=600}"
: "${FLEET_PAIR_POLL_S:=60}"; : "${FLEET_PAIR_LEAD_POLL_S:=30}"; : "${FLEET_PAIR_GONE_READS:=3}"
: "${FLEET_PAIR_START_RETRY_S:=300}"; : "${FLEET_PAIR_EARLY_WAIT_S:=300}"; : "${FLEET_PAIR_LEAD_SLACK_S:=600}"
: "${FLEET_PAIR_STOP_WAIT_TERM_S:=8}"; : "${FLEET_PAIR_CMD_TIMEOUT_S:=20}"
: "${FLEET_PAIR_FIND_POLL_S:=15}"; : "${FLEET_PAIR_UNKNOWN_READS:=3}"; : "${FLEET_PAIR_UNKNOWN_WAIT_S:=20}"
: "${FLEET_PAIR_MARKER_WAIT_S:=10}"; : "${FLEET_PAIR_PROBE_POLL_S:=2}"
# a partner withdraws (release_failed) after this many polls in a row whose release of a pending lead read back a nice that is not 0
: "${FLEET_PAIR_RELEASE_TRIES:=10}"
# the bound of each cluster command in the main shell's polling loops of both jobs: bash runs a trap only after the foreground command
# ends, so this bounds how late a TERM is acted on (KillWait 30 s); the other calls keep FLEET_PAIR_CMD_TIMEOUT_S
: "${FLEET_PAIR_LOOP_CMD_T:=6}"
PAIR_LEAD_NAME=trap-fleet-pair-lead; PAIR_PARTNER_NAME=trap-fleet-pair-partner

pair_user() { echo "${USER:-$(id -un 2>/dev/null)}"; }
pair_now() { date +%s; }
pair_stamp() { date +%Y-%m-%dT%H:%M:%S; }
pair_secs() {   # [D-]HH:MM:SS | HH:MM:SS | MM:SS -> seconds; empty when unparsable (UNLIMITED, INVALID, ...)
  echo "$1" | tr -d ' \r' | awk '{ t = $0; d = 0; if (t ~ /^[0-9]+-/) { split(t, a, "-"); d = a[1]; t = a[2] }
    n = split(t, p, ":"); if (t !~ /^[0-9:]+$/ || n < 2 || n > 3) exit; if (n == 2) { h = 0; m = p[1]; s = p[2] } else { h = p[1]; m = p[2]; s = p[3] }
    print d * 86400 + h * 3600 + m * 60 + s }'
}
pair_fmt_limit() {   # seconds -> HH:MM:SS, or D-HH:MM:SS from one day on
  local s="$1" d
  d=$((s / 86400)); s=$((s % 86400))
  if [ "$d" -gt 0 ]; then printf '%d-%02d:%02d:%02d' "$d" $((s / 3600)) $(((s % 3600) / 60)) $((s % 60))
  else printf '%02d:%02d:%02d' $((s / 3600)) $(((s % 3600) / 60)) $((s % 60)); fi
}
pair_folder() { echo "${DELTA_WORK:-/work/nvme/bjup/trap}/results/delta_job_logs/pair-$1"; }
pair_kv() {   # pair_kv FILE KEY: the value of the first KEY=... line (a line may hold several KEY=VALUE words)
  [ -f "$1" ] || return 1
  tr -d '\r' < "$1" | tr ' ' '\n' | sed -n "s/^$2=//p" | head -1
}

# ---- every cluster command runs under timeout; PAIR_CMD_T overrides the bound, PAIR_DEADLINE (epoch seconds) caps it
pair_cmd() {
  local t="${PAIR_CMD_T:-$FLEET_PAIR_CMD_TIMEOUT_S}" left
  if [ -n "${PAIR_DEADLINE:-}" ]; then
    left=$((PAIR_DEADLINE - $(pair_now)))
    [ "$left" -ge 1 ] || return 124
    [ "$left" -ge "$t" ] || t="$left"
  fi
  timeout "$t" "$@"
}

# ---- events: time|job|role|host|event|details (append-only, every actor)
pair_event() {   # pair_event EVENT DETAILS...
  local ev="$1" d; shift; d=$(printf '%s' "$*" | tr '|\n' '/ ')
  echo "[$(date +%H:%M:%S)] pair $ev: $d"
  [ -z "${PAIR:-}" ] || [ ! -d "$PAIR" ] || echo "$(pair_stamp)|${SLURM_JOB_ID:-none}|${PAIR_ROLE:-?}|$(hostname 2>/dev/null)|$ev|$d" >> "$PAIR/events.log"
}
pair_loud() { pair_event "$@"; echo "PAIR WARNING: $*" >&2; }

# ---- 4a. the state of a job: class|state|reason|priority (class pending held starting running ending other gone unknown);
# ending = COMPLETING, STAGE_OUT, SIGNALING and the end states (COMPLETED, CANCELLED, FAILED, TIMEOUT, NODE_FAIL, OUT_OF_MEMORY, ...)
pair_job_state() {
  local out line st rs pr cls
  out=$(pair_cmd squeue -h -u "$(pair_user)" -o '%i|%T|%r|%Q' 2>/dev/null) || { echo "unknown|-|-|-"; return 0; }
  line=$(printf '%s\n' "$out" | tr -d '\r' | awk -F'|' -v j="$1" '$1 == j { print; exit }')
  [ -n "$line" ] || { echo "gone|-|-|-"; return 0; }
  IFS='|' read -r _ st rs pr <<< "$line"
  case "$st" in
    PENDING) cls=pending; case "$rs" in JobHeld*) cls=held ;; esac; [ "$pr" != "0" ] || cls=held ;;
    CONFIGURING) cls=starting ;;
    RUNNING) cls=running ;;
    COMPLETING|STAGE_OUT|SIGNALING) cls=ending ;;
    # a job that has ended (squeue -u lists these only for a short time, if at all): counted as ending, never as other
    COMPLETED|CANCELLED|FAILED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE) cls=ending ;;
    *) cls=other ;;
  esac
  echo "$cls|$st|$rs|$pr"
}
# pair_observe ID: one read per poll of the WATCHED job; sets PS_CLASS (this read), PS_LINE, PS_DEAD=1 once the job is GONE
# (FLEET_PAIR_GONE_READS consecutive gone answers, one per call); logs a state event on every change of class and every unknown.
# PS_ENDING_IS_GONE=1 (the partner after the lead's claim): an ending read counts like a gone read (a lead that ends after its claim
# will not come back; squeue may list it for up to MinJobAge 300 s)
PS_CLASS=""; PS_LINE=""; PS_LAST=""; PS_GONE_N=0; PS_DEAD=0; PS_ENDING_IS_GONE=0
pair_observe() {
  PS_LINE=$(pair_job_state "$1"); PS_CLASS="${PS_LINE%%|*}"
  if [ "$PS_CLASS" = "gone" ] || { [ "$PS_ENDING_IS_GONE" = "1" ] && [ "$PS_CLASS" = "ending" ]; }; then PS_GONE_N=$((PS_GONE_N + 1)); else PS_GONE_N=0; fi
  if [ "$PS_CLASS" != "$PS_LAST" ] || [ "$PS_CLASS" = "unknown" ]; then pair_event state "job=$1 $PS_LINE gone_reads=$PS_GONE_N"; fi
  PS_LAST="$PS_CLASS"
  if [ "$PS_DEAD" = "0" ] && [ "$PS_GONE_N" -ge "$FLEET_PAIR_GONE_READS" ]; then
    PS_DEAD=1
    pair_event gone "job=$1 after $PS_GONE_N reads; sacct: $(pair_cmd sacct -j "$1" -X -n -o State 2>/dev/null | tr -s ' \r\n' ' ' | cut -c1-80)"
  fi
}

# ---- nice: read (scontrol show job -o, the Nice= word) and set with read-back
pair_job_field() {   # pair_job_field ID KEY: the value of KEY= in scontrol show job ID -o; return 1 when unreadable
  local out
  out=$(pair_cmd scontrol show job "$1" -o 2>/dev/null) || return 1
  printf '%s\n' "$out" | tr -d '\r' | head -1 | tr ' ' '\n' | sed -n "s/^$2=//p" | head -1
}
pair_nice_get() { local v; v=$(pair_job_field "$1" Nice) || return 1; case "$v" in ''|*[!0-9-]*) return 1 ;; esac; echo "$v"; }
pair_nice_set() {   # pair_nice_set ID N: scontrol update, then the read-back on stdout; return 0 only when the read-back is N
  local got
  pair_cmd scontrol update JobId="$1" Nice="$2" >/dev/null 2>&1
  got=$(pair_nice_get "$1") || { echo "unreadable"; return 1; }
  echo "$got"; [ "$got" = "$2" ]
}
pair_is_lead_job() {   # pair_is_lead_job ID: this user's trap-fleet-pair-lead job (scontrol: JobName=, UserId=<user>(<uid>));
                       # return 1 when it is another job, 2 when scontrol could not show the job (no such id, an error or a timeout)
  local n u
  n=$(pair_job_field "$1" JobName) || return 2; u=$(pair_job_field "$1" UserId) || return 2
  [ "$n" = "$PAIR_LEAD_NAME" ] && [ "${u%%(*}" = "$(pair_user)" ]
}
pair_remaining() { pair_secs "$(pair_cmd squeue -h -j "$1" -o %L 2>/dev/null | tr -d '\r' | head -1)"; }   # empty when unreadable

# ---- 4b. the one decision of a meeting
pair_claim() {   # pair_claim MEET by_lead|by_partner TEXT: return 0 when this caller made MEET/decided (it then writes its marker)
  mkdir "$1/decided" 2>/dev/null || return 1
  echo "$3" > "$1/decided/.$2.tmp" && mv "$1/decided/.$2.tmp" "$1/decided/$2"
  return 0
}
pair_marker_wait() {   # pair_marker_wait MEET: the marker of decided/ (by_lead or by_partner), waiting up to FLEET_PAIR_MARKER_WAIT_S
  local t0; t0=$(pair_now)
  while :; do
    [ ! -e "$1/decided/by_lead" ] || { echo by_lead; return 0; }
    [ ! -e "$1/decided/by_partner" ] || { echo by_partner; return 0; }
    [ $(( $(pair_now) - t0 )) -lt "$FLEET_PAIR_MARKER_WAIT_S" ] || return 1
    sleep 1
  done
}

# ---- the engine counts and names of both jobs: the lines of slurm/fleet_hetjob.sbatch, called by both jobs with
# (lead partition, partner partition), so both compute identical FLEET_N, FLEET_N_1, FLEET_NAMES_1 (exported)
pair_counts() {
  local ngpu0 ngpu1 i
  ngpu0=$(echo "$1" | sed -n 's/^gpu[A-Za-z0-9]*x\([0-9][0-9]*\)$/\1/p'); ngpu1=$(echo "$2" | sed -n 's/^gpu[A-Za-z0-9]*x\([0-9][0-9]*\)$/\1/p')
  : "${FLEET_N:=$ngpu0}"; : "${FLEET_N_1:=$ngpu1}"; export FLEET_N FLEET_N_1
  case "$FLEET_N$FLEET_N_1" in ''|*[!0-9]*) echo "FATAL: the engine counts FLEET_N='$FLEET_N' FLEET_N_1='$FLEET_N_1' are not integers" >&2; return 1 ;; esac
  if [ -z "${FLEET_NAMES_1:-}" ]; then
    if [ -n "${FLEET_NAMES:-}" ]; then
      [ "$(echo "$FLEET_NAMES" | wc -w | tr -d ' ')" -eq $((FLEET_N + FLEET_N_1)) ] || { echo "FATAL: FLEET_NAMES must name all $((FLEET_N + FLEET_N_1)) engines, the lead's first" >&2; return 1; }
      FLEET_NAMES_1=$(echo "$FLEET_NAMES" | tr -s ' ' '\n' | grep . | tail -n "$FLEET_N_1" | paste -sd' ' -)
    else
      FLEET_NAMES_1=""; i=0; while [ "$i" -lt "$FLEET_N_1" ]; do FLEET_NAMES_1="$FLEET_NAMES_1${FLEET_NAMES_1:+ }e$((FLEET_N + i))"; i=$((i + 1)); done
    fi
  fi
  export FLEET_NAMES_1
}
pair_het_mode() { case "$1" in fleet_pair_smoke) echo fleet_het_smoke ;; fleet_pair_run) echo fleet_het_run ;; esac; }
pair_share_vars() {   # pair_share_vars MEET: FLEET_SHARE and the file names of the heterogeneous job, exported
  export FLEET_SHARE="$1" FLEET_PROBE_FILE="$1/probe_1.txt" FLEET_GO_FILE="$1/go_1" FLEET_STOP_FILE="$1/stop" \
         FLEET_EP_FILE="$1/endpoints_1.tsv" FLEET_FAIL_FILE="$1/failed_1.txt" FLEET_STOPPED_FILE="$1/stopped_1.txt" \
         FLEET_DEAD_FILE="$1/dead_1.txt"
}

# ---- records of each job: $PAIR/job-<job id>/pair_settings.txt and closing.txt
pair_settings_write() {   # pair_settings_write DIR LEAD PARTNER MEET
  mkdir -p "$1" 2>/dev/null || return 0
  { echo "role=${PAIR_ROLE:-?} lead_job=$2 partner_job=$3 meet=$4 mode=${FLEET_PAIR_MODE:-}"
    local v; for v in $(compgen -v FLEET_PAIR_ | sort); do eval "echo \"$v=\${$v}\""; done
  } > "$1/pair_settings.txt" 2>/dev/null || true
}
PAIR_CLOSED=0
pair_close() {   # pair_close RC OUTCOME TAG [REASON]: the job's DELTA_PAIR_END line (stdout, events.log, job-<id>/closing.txt), once
  [ "$PAIR_CLOSED" = "0" ] || return 0
  PAIR_CLOSED=1
  local line="DELTA_PAIR_END role=${PAIR_ROLE:-?} mode=${FLEET_PAIR_MODE:-?} lead=${PAIR_LEAD_ID:--} partner=${PAIR_PARTNER_ID:--} meet=${MEET:--} outcome=$2 failed=[$3]${4:+ reason=$4} rc=$1"
  echo "$line"
  [ -z "${PAIR:-}" ] || [ ! -d "$PAIR" ] || {
    echo "$(pair_stamp)|${SLURM_JOB_ID:-none}|${PAIR_ROLE:-?}|$(hostname 2>/dev/null)|end|$line" >> "$PAIR/events.log"
    mkdir -p "$PAIR/job-${SLURM_JOB_ID:-none}" 2>/dev/null && echo "$line" > "$PAIR/job-${SLURM_JOB_ID:-none}/closing.txt"
  }
  return 0
}
pair_sleep() {   # pair_sleep N: a sleep that a trap interrupts at once (sleep N & wait); PAIR_SLEEP_PID for the trap to kill
  sleep "$1" & PAIR_SLEEP_PID=$!
  wait "$PAIR_SLEEP_PID" 2>/dev/null
  PAIR_SLEEP_PID=""
}
pair_kill_sleep() { [ -z "${PAIR_SLEEP_PID:-}" ] || kill "$PAIR_SLEEP_PID" 2>/dev/null; PAIR_SLEEP_PID=""; }

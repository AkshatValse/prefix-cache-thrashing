#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.out
#
# A RELAY (ruling R30; relay/DESIGN.md Sec. 3): a job queued early, braked with --nice, that starts the real wave-2 job of one key
# from the tree its POINTER names. Account, partition, GPU request, time limit, job name and nice are NOT in this file: submit only
# with  bash slurm/delta_submit.sh <partition> <limit> MODE=relay RELAY_KEY=<key> RELAY_TARGET=fleet_calib|runlist ...
# At start: RELAY_BEGIN; the account, partition and limit checks; the wait for <late>/<key>.ptr (RELAY_WAIT_S, polled every
# RELAY_POLL_S); a void pointer ends it; the checks of the pointer (each a refusal word, nothing run); the pointed tree's own
# `bash slurm/delta_submit.sh <p> <l> --at-start <words>`; the claim (mkdir <late>/claims/<key>); RELAY_START; exec of the job script.
# Every end prints one RELAY_END line (void: exit 0; refused: exit 3). The lines go to stdout and to <late>/log/<key>.<job id>.txt.
# This file is copied by the scheduler at submission: it reads nothing of the relay tree but its COMMIT (for the banner word).
# Overrides (tests): DELTA_LATE_DIR (given by the helper; default /projects/bjup/trap/late), RELAY_TREE_ROOT (default /projects/bjup/trap), RELAY_POLL_S.

R_LATE="${DELTA_LATE_DIR:-/projects/bjup/trap/late}"; R_ROOT="${RELAY_TREE_ROOT:-/projects/bjup/trap}"
R_POLL="${RELAY_POLL_S:-15}"; R_WAIT="${RELAY_WAIT_S:-300}"; R_ID="${SLURM_JOB_ID:-none}"; R_KEY="${RELAY_KEY:-}"
R_TARGET="${RELAY_TARGET:-}"; R_LOGF=""
R_TO="${RELAY_STEP_TIMEOUT_S:-900}"; R_XF="${RELAY_TEST_EXEC_FAIL:-}"   # tests only: a shorter step bound; an exec that fails
case "$R_KEY" in [A-Za-z0-9]*) case "$R_KEY" in *[!A-Za-z0-9_.-]*) ;; *) R_LOGF="$R_LATE/log/$R_KEY.$R_ID.txt" ;; esac ;; esac
rl() { echo "$*"; [ -z "$R_LOGF" ] || { mkdir -p "$R_LATE/log" 2>/dev/null; echo "$*" >> "$R_LOGF"; } 2>/dev/null; return 0; }
r_one() { printf '%s' "$*" | tr '\r\n\t' '   ' | cut -c1-400; }
refuse() { local w="$1"; shift; rl "RELAY_END status=refused reason=$w detail=$(r_one "$*")"; exit 3; }
r_secs() {   # [D-]HH:MM:SS | HH:MM:SS | MM:SS -> seconds, empty if unparsable
  echo "$1" | tr -d ' \r' | awk '{ t = $0; d = 0; if (t ~ /^[0-9]+-/) { split(t, a, "-"); d = a[1]; t = a[2] }
    n = split(t, p, ":"); if (t !~ /^[0-9:]+$/ || n < 2 || n > 3) exit; if (n == 2) { h = 0; m = p[1]; s = p[2] } else { h = p[1]; m = p[2]; s = p[3] }
    print d * 86400 + h * 3600 + m * 60 + s }'
}
R_SCJ=""; [ "$R_ID" = "none" ] || R_SCJ=$(timeout 30 scontrol show job "$R_ID" -o 2>/dev/null | tr -d '\r' | head -1)
r_sc() { printf '%s\n' "$R_SCJ" | tr ' ' '\n' | sed -n "s/^$1=//p" | head -1; }
R_ACCT="${SLURM_JOB_ACCOUNT:-$(r_sc Account)}"; R_PART="${SLURM_JOB_PARTITION:-$(r_sc Partition)}"; R_LIM=$(r_sc TimeLimit)
if [ -z "$R_LIM" ] && [ "$R_ID" != "none" ]; then R_LIM=$(timeout 30 squeue -h -j "$R_ID" -o %l 2>/dev/null | tr -d ' \r' | head -1); fi
R_NODE="${SLURMD_NODENAME:-$(hostname 2>/dev/null)}"
R_C8=$(tr -d '\r' < "${SLURM_SUBMIT_DIR:-$PWD}/COMMIT" 2>/dev/null | grep -m1 -v '^[[:space:]]*$' | awk '{ print substr($1, 1, 8) }')
rl "RELAY_BEGIN key=$R_KEY job=$R_ID node=$R_NODE partition=$R_PART limit=$R_LIM nice=$(r_sc Nice) wait_s=$R_WAIT relay_commit=${R_C8:-unknown} time=$(date -Is)"

# ---- the relay's own words and the guard (account, partition, limit), before any wait
[ -n "$R_LOGF" ] || refuse relay_env "RELAY_KEY='$R_KEY' is empty or not [A-Za-z0-9][A-Za-z0-9_.-]*"
case "$R_TARGET" in fleet_calib) ;; runlist) case "$R_KEY" in *.*) ;; *) refuse relay_env "a runlist key is <list_id>.<job>, got '$R_KEY'" ;; esac ;;
  *) refuse relay_env "RELAY_TARGET must be fleet_calib|runlist, got '$R_TARGET'" ;; esac
case "$R_WAIT" in ''|*[!0-9]*) refuse relay_env "RELAY_WAIT_S='$R_WAIT' is not an integer" ;; esac
[ "$R_WAIT" -le 900 ] || refuse relay_env "RELAY_WAIT_S=$R_WAIT is above 900"
case "$R_POLL" in ''|0|*[!0-9]*) refuse relay_env "RELAY_POLL_S='$R_POLL' is not a positive integer" ;; esac
case "$R_TO" in ''|0|*[!0-9]*) refuse relay_env "RELAY_STEP_TIMEOUT_S='$R_TO' is not a positive integer" ;; esac
[ "$R_TO" -le 900 ] || R_TO=900
command -v timeout >/dev/null 2>&1 || refuse no_timeout "the command timeout is not on the PATH: verify_tree and --at-start would run unbounded"
case "${DELTA_ACCOUNT:-}" in *-gpu) ;; *) refuse account "DELTA_ACCOUNT='${DELTA_ACCOUNT:-}' is empty or does not end in -gpu" ;; esac
[ "$R_ACCT" = "$DELTA_ACCOUNT" ] || refuse account "the job's account is '$R_ACCT', DELTA_ACCOUNT is '$DELTA_ACCOUNT'"
[ -n "$R_PART" ] && [ "$R_PART" = "${DELTA_PARTITION:-}" ] || refuse partition "the job's partition is '$R_PART', DELTA_PARTITION is '${DELTA_PARTITION:-}'"
case "$R_PART" in *-preempt) refuse partition "partition '$R_PART' is a -preempt partition" ;; esac
R_LIM_S=$(r_secs "$R_LIM"); [ -n "$R_LIM_S" ] || refuse limit "the job's time limit cannot be read (scontrol, squeue): '$R_LIM'"

# ---- the wait for the pointer
R_PTR="$R_LATE/$R_KEY.ptr"; R_T0=$(date +%s)
while [ ! -f "$R_PTR" ]; do
  R_W=$(( $(date +%s) - R_T0 ))
  [ "$R_W" -lt "$R_WAIT" ] || { rl "RELAY_END status=void reason=no_pointer waited_s=$R_W"; exit 0; }
  R_S=$(( R_WAIT - R_W )); [ "$R_S" -le "$R_POLL" ] || R_S="$R_POLL"; sleep "$R_S"
done

# ---- the pointer: name=value lines, known names, no CR, no blank line, no name twice; void= ends the relay at once
declare -A P=(); R_BAD=""
LC_ALL=C grep -q $'\r' "$R_PTR" 2>/dev/null && R_BAD="a CR byte in the pointer"
while IFS= read -r R_L || [ -n "$R_L" ]; do
  case "$R_L" in [a-z]*=*) ;; *) R_BAD="${R_BAD:-a line that is not name=value: '${R_L:0:60}'}"; continue ;; esac
  R_N="${R_L%%=*}"
  case "$R_N" in relay_format|key|relay_job|tree|commit|tree_sha256|list|list_sha256|job_line|written|void) ;;
    *) R_BAD="${R_BAD:-unknown field '$R_N'}"; continue ;; esac
  [ -z "${P[$R_N]+x}" ] || R_BAD="${R_BAD:-field '$R_N' twice}"
  P[$R_N]="${R_L#*=}"
done < "$R_PTR"
[ -z "${P[void]+x}" ] || { rl "RELAY_END status=void reason=pointer_void text=$(r_one "${P[void]}")"; exit 0; }
[ -z "$R_BAD" ] || refuse pointer_format "$R_BAD"
[ "${P[relay_format]:-}" = "1" ] || refuse pointer_format "relay_format is '${P[relay_format]:-}', not 1"
for R_N in key relay_job tree commit tree_sha256 list list_sha256 job_line written; do [ -n "${P[$R_N]:-}" ] || refuse pointer_format "field '$R_N' is missing or empty"; done
[[ "${P[commit]}" =~ ^[0-9a-f]{40}$ ]] || refuse pointer_format "commit '${P[commit]}' is not 40 hex"
[[ "${P[tree_sha256]}" =~ ^[0-9a-f]{64}$ ]] && [[ "${P[list_sha256]}" =~ ^[0-9a-f]{64}$ ]] || refuse pointer_format "tree_sha256 or list_sha256 is not 64 hex"
[[ "${P[list]}" =~ ^runlists/[A-Za-z0-9_.-]+$ ]] || refuse pointer_format "list '${P[list]}' is not runlists/<file>"
for R_F in "$R_LATE/$R_KEY".ptr?* "$R_LATE/.$R_KEY".tmp*; do [ ! -e "$R_F" ] || refuse pointer_format "a second pointer or a leftover file: ${R_F##*/}"; done

[ "${P[relay_job]}" = "$R_ID" ] || refuse other_job "the pointer names relay ${P[relay_job]}, this is $R_ID"

read -ra W <<< "${P[job_line]}"
r_word() { local w; for w in "${W[@]:2}"; do case "$w" in "$1"=*) echo "${w#*=}"; return 0 ;; esac; done; return 1; }
R_LB="${P[list]##*/}"; R_STEM="${R_LB%.*}"; R_MODE=$(r_word MODE)
[ "${P[key]}" = "$R_KEY" ] || refuse key_mismatch "the pointer's key is '${P[key]}', this relay's is '$R_KEY'"
if [ "$R_TARGET" = "fleet_calib" ]; then
  [ "$R_MODE" = "fleet_calib" ] || refuse key_mismatch "job_line MODE is '$R_MODE', the relay's target is fleet_calib"
  [ "$R_STEM" = "$R_KEY" ] || refuse key_mismatch "list '${P[list]}' is not the key's"
  [ "$(r_word FLEET_RUNS)" = "${P[list]}" ] || refuse key_mismatch "job_line FLEET_RUNS='$(r_word FLEET_RUNS)' is not the list '${P[list]}'"
else
  [ "$R_MODE" = "runlist" ] || refuse key_mismatch "job_line MODE is '$R_MODE', the relay's target is runlist"
  [ "$R_STEM.$(r_word RUNLIST_JOB)" = "$R_KEY" ] || refuse key_mismatch "list stem '$R_STEM' and RUNLIST_JOB '$(r_word RUNLIST_JOB)' are not the key '$R_KEY'"
  [ "$(r_word RUNLIST)" = "${P[list]}" ] || refuse key_mismatch "job_line RUNLIST='$(r_word RUNLIST)' is not the list '${P[list]}'"
fi

R_TREE="${P[tree]}"; R_C8P="${P[commit]:0:8}"
[ "$R_TREE" = "$R_ROOT/repo_$R_C8P" ] || refuse tree_path "tree '$R_TREE' is not $R_ROOT/repo_$R_C8P"
case "$R_MODE" in fleet_*) R_JS=slurm/fleet_job.sbatch ;; *) R_JS=slurm/delta_job.sbatch ;; esac
[ -d "$R_TREE" ] && [ -f "$R_TREE/slurm/delta_submit.sh" ] && [ -f "$R_TREE/$R_JS" ] || refuse tree_path "no tree with slurm/delta_submit.sh and $R_JS at '$R_TREE'"
R_CF=$(tr -d '\r' < "$R_TREE/COMMIT" 2>/dev/null | grep -m1 -v '^[[:space:]]*$' | awk '{ print $1 }')
[[ "$R_CF" =~ ^[0-9a-f]{8,40}$ ]] && [[ "${P[commit]}" == "$R_CF"* ]] || refuse commit "the tree's COMMIT says '$R_CF', the pointer '${P[commit]}'"

R_PY="${DELTA_TOOL_PY:-${DELTA_ENV_GEN:-${DELTA_ROOT:-/projects/bjup/trap}/envs/swapp}/bin/python}"
[ -x "$R_PY" ] || refuse tree_verify "no helper python at '$R_PY' (DELTA_TOOL_PY)"
R_OUT=$(timeout -k 10 "$R_TO" "$R_PY" -I "$R_TREE/slurm/delta/verify_tree.py" "$R_TREE" --expect-manifest-sha256 "${P[tree_sha256]}" 2>&1); R_RC=$?
[ "$R_RC" != "124" ] && [ "$R_RC" != "137" ] || refuse step_timeout "verify_tree.py ran over ${R_TO}s (rc=$R_RC)"
[ "$R_RC" = "0" ] && printf '%s\n' "$R_OUT" | tr -d '\r' | grep -qx 'manifest_sha256_match=true' \
  || refuse tree_verify "rc=$R_RC $(printf '%s\n' "$R_OUT" | tr -d '\r' | grep -E '^(result|manifest_sha256_match|files_listed|MISSING|CHANGED|EXTRA)' | head -4 | tr '\n' ' ')"

R_LS=$(sha256sum "$R_TREE/${P[list]}" 2>/dev/null | cut -c1-64)
[ "$R_LS" = "${P[list_sha256]}" ] || refuse list_sha256 "the list's sha256 is '$R_LS', the pointer's '${P[list_sha256]}'"

case "${P[job_line]}" in *[\"\'\\\`\$]*) refuse job_line "job_line holds a quote, a backslash or a \$" ;; esac
[ "${#W[@]}" -ge 3 ] || refuse job_line "job_line has no VAR words"
for R_V in "${W[@]:2}"; do
  [[ "$R_V" =~ ^[A-Z][A-Z0-9_]*= ]] || refuse job_line "word '$R_V' is not NAME=value with NAME [A-Z][A-Z0-9_]*"
  case "${R_V%%=*}" in RELAY_*|SLURM_*|SBATCH_*|BASH_ENV|ENV|PATH|LD_*|IFS|PS4|SHELLOPTS|PYTHON*|DELTA_REPO|DELTA_LATE_DIR|DELTA_PARTITION|DELTA_TIME_LIMIT|DELTA_ACCOUNT)
    refuse job_line "word '${R_V%%=*}' is not a list word" ;; esac
done
if [ "$R_TARGET" = "fleet_calib" ]; then
  R_JP='# job: bash slurm/delta_submit.sh '
  R_N=$(grep -c "^$R_JP" "$R_TREE/${P[list]}")
  [ "$R_N" = "1" ] || refuse job_line "the list has $R_N '# job:' lines, not 1"
  R_JL=$(grep "^$R_JP" "$R_TREE/${P[list]}"); R_JL="${R_JL#"$R_JP"}"
  [ "$R_JL" = "${P[job_line]}" ] || refuse job_line "not byte-equal to the list's '# job:' line"
else
  [ "$(r_word RUNLIST_SHA256)" = "${P[list_sha256]}" ] || refuse job_line "RUNLIST_SHA256 is not the pointer's list_sha256"
  [ "$(r_word TREE_SHA256)" = "${P[tree_sha256]}" ] || refuse job_line "TREE_SHA256 is not the pointer's tree_sha256"
fi
[ "${W[0]}" = "$R_PART" ] || refuse partition "job_line partition '${W[0]}', the job's '$R_PART'"
R_PL_S=$(r_secs "${W[1]}"); [ -n "$R_PL_S" ] || refuse limit "job_line limit '${W[1]}' is unparsable"
[ "$R_LIM_S" = "$R_PL_S" ] || refuse limit "$R_LIM vs ${W[1]}"
grep -q -- '--at-start' "$R_TREE/slurm/delta_submit.sh" || refuse tree_too_old "its slurm/delta_submit.sh has no --at-start"
R_CLAIM="$R_LATE/claims/$R_KEY"
[ ! -e "$R_CLAIM" ] || refuse claimed "$(cat "$R_CLAIM/info.txt" 2>/dev/null | tr '\n' ' ')"

# ---- the pointed tree's own checks (--at-start writes its submissions row only on success), then the claim
for R_V in $(compgen -v RELAY_); do unset "$R_V"; done; unset MODE
R_TMP=$(mktemp 2>/dev/null || echo "/tmp/relay_at_start.$R_ID.$$")
( cd "$R_TREE" && DELTA_SUBMIT_PY="$R_PY" timeout -k 10 "$R_TO" bash slurm/delta_submit.sh "${W[0]}" "${W[1]}" --at-start "${W[@]:2}" ) > "$R_TMP" 2>&1; R_RC=$?
cat "$R_TMP"; R_REF=$(grep "^REFUSED: " "$R_TMP" | tail -1); rm -f "$R_TMP"
[ "$R_RC" != "124" ] && [ "$R_RC" != "137" ] || refuse step_timeout "--at-start ran over ${R_TO}s (rc=$R_RC)"
[ "$R_RC" = "0" ] || refuse at_start_refused "${R_REF:-the helper exited $R_RC}"
mkdir -p "$R_LATE/claims" 2>/dev/null
mkdir "$R_CLAIM" 2>/dev/null || { sleep 2; refuse claimed "$(cat "$R_CLAIM/info.txt" 2>/dev/null | tr '\n' ' ')"; }
printf 'job=%s\nnode=%s\ntime=%s\ncommit=%s\nkey=%s\ntree=%s\n' "$R_ID" "$R_NODE" "$(date -Is)" "${P[commit]}" "$R_KEY" "$R_TREE" > "$R_CLAIM/info.txt"
rl "RELAY_START key=$R_KEY tree=$R_TREE commit=${P[commit]} list=${P[list]} list_sha256=${P[list_sha256]} limit=${W[1]} claim=late/claims/$R_KEY"
unset DELTA_LATE_DIR
for R_V in "${W[@]:2}"; do export "$R_V"; done
export DELTA_PARTITION="${W[0]}" DELTA_TIME_LIMIT="${W[1]}" DELTA_REPO="$R_TREE"
cd "$R_TREE" || refuse tree_path "cd '$R_TREE' failed"
R_SH=bash; [ -z "$R_XF" ] || R_SH=/nonexistent/relay-test/bash
shopt -s execfail
exec "$R_SH" "$R_TREE/$R_JS"
echo "start_failed=exec $R_SH $R_TREE/$R_JS failed (rc=$?) time=$(date -Is)" >> "$R_CLAIM/info.txt"
refuse exec "exec $R_SH $R_TREE/$R_JS failed"

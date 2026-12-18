#!/usr/bin/env bash
# The one way to submit a Delta job (slurm/delta_job.sbatch). Run it from the top of the repository copy:
#
#   bash slurm/delta_submit.sh <partition> <HH:MM:SS> [--dry-run] [--sbatch-arg ARG]... VAR=VALUE...
#
#   bash slurm/delta_submit.sh gpuA100x4-interactive 00:35:00 MODE=b0_tp TP_LIST=4
#   bash slurm/delta_submit.sh gpuA100x4 01:00:00 --dry-run --sbatch-arg --exclude=gpua076 MODE=b0_tp TP_LIST="1 4"
#
# DELTA_ACCOUNT must be set in the environment and end in -gpu. MODE must be one of the VAR=VALUE words; every other variable of the
# job (notes/DELTA_BRINGUP_2026-11-14.md, Sec. 5) goes there too, so that the record of the submission is complete.
#
# What it does, in this order, and refuses (exit 2, "REFUSED: ...", nothing submitted) at the first thing that is wrong:
#   1. the working directory is the top of a repository copy; no SBATCH_* variable is set (they override the job's own lines);
#      DELTA_ACCOUNT is set and ends in -gpu;
#   2. the partition name gives the GPU request (gpuA100x4 gpu:nvidia_a100:4, gpuA40x4 gpu:nvidia_a40:4, gpuA100x8 gpu:nvidia_a100:8,
#      gpuH200x8 gpu:h200:8, each also with -interactive or -preempt; any other name is refused); an -interactive partition takes
#      at most 01:00:00; a -preempt partition needs DELTA_ALLOW_PREEMPT=1 among the variables;
#   3. the time limit holds the plan: the job's own arithmetic (delta_planned_s of slurm/delta_common.sh, sourced here and run for the
#      MODE and variables given and the GPU count of the partition) plus TIME_MARGIN_S plus 60 s must not exceed the limit. The job
#      checks the same sum about 25 s after it starts and stops; here it is caught before it is queued. The smallest limit that passes,
#      rounded up to 5 minutes, is named in the refusal;
#   4. the worst-case charge (GPUs x hours x the partition's factor) is printed and, when the command "accounts" exists, set against the
#      balance on the line that names DELTA_ACCOUNT: a balance below the worst case is refused;
#   5. sbatch --test-only (account, partition, gres, time and the extra sbatch arguments; the variables in the environment) prints the
#      scheduler's estimate; without --dry-run the same sbatch is then run with --parsable and the job id is printed;
#   6. one tab-separated line is appended to ${DELTA_WORK:-/work/nvme/bjup/trap}/logs/submissions.tsv (time, job id or DRY-RUN, partition,
#      limit, gres, the estimate, the variables, the working directory, the commit); when the folder cannot be created a note says so.
#      The job id is the last non-empty line of sbatch's standard output (up to a ";"); when it cannot be read the job may be queued: the
#      submission is recorded with the id UNKNOWN, a note names squeue, and the exit status is 1.
#
# MODE=runlist (slurm/delta_runlist.sh; variables RUNLIST, RUNLIST_SHA256, RUNLIST_JOB and, for a list whose pin is strict, TREE_SHA256):
#   step 3 takes the plan from slurm/delta/runlist.py (plan) instead of the job's own arithmetic, and refuses a time limit that is not the
#   list's own; before sbatch (so that a refusal costs no queue wait) it checks the list's sha256 against RUNLIST_SHA256, every rule of the
#   list (runlist.py validate), the partition family, the tree against its MANIFEST.sha256 and TREE_SHA256 (verify_tree.py) and the three
#   environment hashes of the header against this node's environments (the job's own record_environment). For a pin of "strict" any
#   difference is a refusal; for "record" it is printed and the job records it. The tools run with ${DELTA_SUBMIT_PY:-python3} (3.9+).
#   A -preempt partition with DELTA_ALLOW_PREEMPT=1 adds --requeue --open-mode=append to the sbatch lines (only for this mode); a --sbatch-arg
#   --requeue, --open-mode or --no-requeue, any SLURM_* VAR word and a SLURM_RESTART_COUNT in this shell are refused. The environments are those of the
#   job: the VAR=VALUE words are exported and the job's own variable refusals and header comparison run here, so a refusal costs no queue wait.
#   Round R2a (format /2 and the node rules, design B.2 step 1): the helper also runs the checks format /2 adds (set_paths_exist, start_gate_files,
#   fill_reproduces: runlist.py list-check, a strict pin refuses on a difference), the job's pin rules (the marker root and the timing knobs of a strict
#   list), and gives sbatch --job-name and --exclude itself, so a --sbatch-arg --job-name, --exclude, --nodelist or their short forms is refused:
#     NAME     "cb-<stage>-<12 hex of the Freeze tag commit>-<job>" for a registered list (pin strict, stage not c0r or shakedown; the commit is
#              DELTA_FREEZE_COMMIT in this shell's environment: 12 to 40 lower-case hex digits, the first 12 are used), and
#              "cbr-<stage>-<12 hex>-<job>" for a REHEARSAL list (list_id begins with cellb_rh_) that takes the registered branch (pin strict, stage
#              not c0r or shakedown): same freeze-commit and blocklist steps, but the prefix cbr- matches neither cb-* (R-LOCK, the collector) nor cb0-*, and
#              "cb0-<stage>-<job>" for a list with pin record or stage c0r or shakedown (these never lock the cell), and
#              "dw-<stage>-<job>" for a list whose list_id begins dcal_ or dw_ (the paper's new tests of 2026-12, never cell B's), whatever its pin and
#              stage: this rule is taken first, so no dcal_ or dw_ list is ever named cb-, cbr- or cb0-; such a list is not a registered one (no
#              DELTA_FREEZE_COMMIT is asked, the tree's blocklist file is not read), and its exclude_nodes, the claimed nodes of its group,
#              DELTA_NODE_BLOCKLIST and the duplicate guard apply as to any list; the name does not carry the list_id, so two such lists with the
#              same stage and job (dw_a and dcal_a, a list and its rerun list) share one name and the guard refuses the second while the first is
#              pending or running (give a list that must run beside another a stage or job of its own); only the exact lower-case prefixes count;
#     EXCLUDE  the job's exclude_nodes, every node under $RESULTS_ROOT/runlist_state/_nodes/<node_group>/ (a node on which a run of the group began;
#              format /2 only), the nodes of the JSON list in the tree's file prereg/cellb/records/blocklist.json (REQUIRED for a registered /2 list:
#              pin strict, stage not c0r or shakedown; a missing or unreadable file is a refusal, [] is a valid file) and those of the file
#              DELTA_NODE_BLOCKLIST when that variable is set (also a refusal when unreadable); sbatch gets --exclude=<the union> when it is not empty;
#     GUARD    a pending or running job of $USER that already has that NAME (this list and job) is a refusal (squeue, by name; an unreadable queue
#              is a refusal too).
#   The full sbatch command is printed (also with --dry-run); submissions.tsv gets three more columns for this mode: the job name, the exclude list
#   and the sha256 of the tree's blocklist file ("-" for a list that is not registered).
#
# A fleet_* MODE (slurm/fleet_job.sbatch, one whole node) is refused on a -preempt partition: the job refuses it at its start.
# A fleet_* MODE also gets the job's own RADIX refusals here (fleet_radix_problem of slurm/fleet_common.sh): RADIX other than 0 or 1,
#   and for MODE=fleet_calib a run list whose "# job:" line names another RADIX than the one given (1 when RADIX is not given).
#   FLEET_CALIB_SALT (the content salt of every run of a fleet_calib job) is refused as the job refuses it (another MODE, not a whole
#   number) and, for MODE=fleet_calib, the salt in force is printed ("content salt: ...").
# The MIXED fleet (slurm/fleet_hetjob.sbatch; UNPROVEN on the cluster): a first argument of two partitions joined by "+", component 0 first,
#   bash slurm/delta_submit.sh gpuA100x4+gpuA40x4 03:40:00 --dry-run MODE=fleet_het_smoke
#   bash slurm/delta_submit.sh gpuA100x4+gpuA40x4 03:35:00 MODE=fleet_het_run FLEET_RUNS=runlists/<list>.tsv ...
#   with MODE=fleet_het_smoke or fleet_het_run only (and those modes with no other shape); no -interactive or -preempt partition; no
#   --sbatch-arg. Every step above runs: step 3 takes the plan of the job (fleet_planned_s with component 0's engines local and component 1's
#   as endpoints, plus FLEET_HET_ALLOW_S); step 4 sums the worst case over both components with their factors; step 5 gives the two
#   components on one sbatch line separated by " : ", each with account, partition, gres, --nodes=1 --ntasks=1 --exclusive --mem=0 and the
#   time limit (the shape the scheduler accepted on 2026-12-03), and prints the full command; step 6 records the partition as given and both
#   GPU requests joined by "+".
# The PAIR path of the mixed fleet (slurm/fleet_pair_lead.sbatch and slurm/fleet_pair_partner.sbatch, two ORDINARY jobs that meet at run
#   time; UNPROVEN on the cluster): the same first argument with MODE=fleet_pair_smoke or fleet_pair_run,
#   bash slurm/delta_submit.sh gpuA100x4+gpuA40x4 <lead HH:MM:SS> [--dry-run] MODE=fleet_pair_smoke|fleet_pair_run VAR=VALUE...
#   The partition checks of the heterogeneous path; no --sbatch-arg; the words the helper or the jobs set are refused (FLEET_PAIR_ROLE,
#   FLEET_PAIR_LEAD_JOB, FLEET_PAIR_MODE, FLEET_PAIR_LEAD_PARTITION, FLEET_PAIR_PARTNER_PARTITION, FLEET_PAIR_LEAD_LIMIT_S,
#   FLEET_PAIR_PARTNER_LIMIT_S, FLEET_PROBE_WAIT_S, FLEET_SHARE and the file variables of the heterogeneous job; DELTA_WORK, which is
#   taken from this shell). The FLEET_PAIR_* numbers come from the words, else from this shell (sbatch passes it on), else the defaults;
#   whole numbers without a leading zero. The lead's limit (the
#   argument) holds the plan + TIME_MARGIN_S + 60 s + FLEET_PAIR_LEAD_SLACK_S (600); FLEET_PAIR_EARLY_WAIT_S (300) <= the slack - 240; the
#   partner's limit is the lead's + FLEET_PAIR_WAIT_S (86400) + 1800 s, rounded up to 5 minutes, at most 48:00:00; FLEET_PAIR_GRACE_S
#   (600) + FLEET_PAIR_POLL_S (60) <= 1500; FLEET_PAIR_GONE_READS (3) >= 2; the brake at most 2147483645. The charge is summed
#   over both jobs. sbatch --test-only for both (each --nodes=1 --ntasks=1 --exclusive --mem=0; the lead with --nice=FLEET_PAIR_BRAKE_NICE,
#   100000). Then: the lead (its nice read back: not the brake -> stop), the pair folder (pair.txt, an empty events.log), the pre-flight
#   (scontrol update Nice=0 and back to the brake, each read back; a failure stops before the partner), the partner (--comment=pair-<lead>).
#   Nothing is ever cancelled: a stop prints the scancel line. Two rows in submissions.tsv (one per job). FLEET_PAIR_REUSE_LEAD=<lead id>:
#   only a new partner for a lead that is pending (not held), braked and without a queued or running partner.
# MODE=relay (ruling R30; slurm/relay_job.sbatch): a BRAKED relay job that later starts a wave-2 list from a pointer,
#   bash slurm/delta_submit.sh gpuA40x4 12:30:00 [--dry-run] MODE=relay RELAY_KEY=<list stem> RELAY_TARGET=fleet_calib
#   bash slurm/delta_submit.sh gpuA40x4 12:45:00 [--dry-run] MODE=relay RELAY_KEY=<dw_ list id>.<job> RELAY_TARGET=runlist RELAY_STAGE=<s> RELAY_JOB=<job>
#   words: those above, RELAY_WAIT_S (0..900, default 300) and RELAY_BRAKE_NICE (default 20000), nothing else; no --sbatch-arg; a base
#   partition only. The helper gives --job-name (trap-fleet, or dw-<stage>-<job>) and --nice=<brake>. Refused: a key with a claim
#   (late/claims/<key>), a pointer (late/<key>.ptr*, late/.<key>.tmp), a live relay (late/relays.tsv and squeue), and for a run-list key
#   a pending or running job of that name. The late folder is DELTA_LATE_DIR (default /projects/bjup/trap/late; it must exist) and
#   reaches the job as a word. Charge on the relay's limit. After sbatch: the brake read back, pre-flight A (Nice=brake-1, then the brake,
#   each read back), the class (held: stop); never a cancel. One row in late/relays.tsv per sbatch (not for --dry-run).
# --at-start (run by a started relay, inside its job, from the POINTED tree's top, with the list's words, MODE=fleet_calib or runlist):
#   steps 1 to 4 as above, no sbatch and no --test-only; SLURM_JOB_PARTITION must be the partition word and the job's Slurm TimeLimit
#   equals the limit word (R30 as amended; both printed and recorded); a run list's duplicate guard skips this job's own id and this node must not be
#   among the excluded nodes. A refusal is ONE line "REFUSED: reason=<word> ..." on stderr, exit 2; success writes one submissions.tsv row
#   (estimate column "relay-start <id> slurm_limit=<limit>") and ends with "AT_START_OK ...".
# With DELTA_LATE_DIR a folder, an ordinary submission of a list whose key has a claim or a live relay is refused.

set -u -o pipefail

REFUSE_WORD=args      # --at-start: the reason word of a refusal (set at each step)
refuse() { if [ "${AT_START:-0}" = "1" ]; then echo "REFUSED: reason=$REFUSE_WORD $*" >&2; else echo "REFUSED: $*" >&2; fi; exit 2; }
usage() { sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }

[ "$#" -ge 2 ] || usage
PARTITION="$1"; LIMIT="$2"; shift 2
DRY=0; SBATCH_ARGS=(); VARS=(); VAR_NAMES=""; AT_START=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --at-start) AT_START=1; shift ;;
    --sbatch-arg)
      [ "$#" -ge 2 ] || refuse "--sbatch-arg needs the argument to pass"
      case "$2" in
        --account*|-A|--partition*|-p|--gres*|--time*|-t|--export*|--test-only|--parsable|--wrap*)
          refuse "--sbatch-arg '$2': the helper gives the account, partition, GPU request, time limit and environment itself" ;;
      esac
      SBATCH_ARGS+=("$2"); shift 2 ;;
    [A-Za-z_]*=*)
      name="${1%%=*}"
      case "$name" in *[!A-Za-z0-9_]*) refuse "'$1' is not a VAR=VALUE word" ;; esac
      case "$name" in SBATCH_*) refuse "$name is an SBATCH_* variable: they override the lines of the job script" ;; esac
      case "$name" in DELTA_ACCOUNT|DELTA_PARTITION|DELTA_PARTITION_1|DELTA_TIME_LIMIT) refuse "$name is given by the environment and the two arguments, not as a VAR=VALUE word" ;; esac
      case "$1" in *$'\t'*|*$'\n'*) refuse "'$name': a tab or a line break in a value cannot be recorded" ;; esac
      VARS+=("$1"); VAR_NAMES="$VAR_NAMES $name"; shift ;;
    *) refuse "unknown argument '$1' (usage: bash slurm/delta_submit.sh <partition> <HH:MM:SS> [--dry-run] [--sbatch-arg ARG]... VAR=VALUE...)" ;;
  esac
done

MODE_V=""; for kv in ${VARS[@]+"${VARS[@]}"}; do case "$kv" in MODE=*) MODE_V="${kv#MODE=}" ;; esac; done
if [ "$MODE_V" = "runlist" ]; then
  # a run-list job keeps its markers, so a restart is only for a -preempt partition and only through DELTA_ALLOW_PREEMPT=1 (step 5 adds the
  # flags itself); a SLURM_* word would pose as the scheduler's own state (a SLURM_RESTART_COUNT makes a first start look like a requeue)
  for kv in ${VARS[@]+"${VARS[@]}"}; do case "$kv" in SLURM_*) refuse "'${kv%%=*}' is a SLURM_* variable: the scheduler sets those, a submission may not (MODE=runlist reads SLURM_RESTART_COUNT to tell a restart)" ;; esac; done
  [ -z "${SLURM_RESTART_COUNT:-}" ] || refuse "SLURM_RESTART_COUNT is set in this shell (${SLURM_RESTART_COUNT}): it would reach the job and make its first start look like a restart; unset it"
  for kv in ${SBATCH_ARGS[@]+"${SBATCH_ARGS[@]}"}; do
    case "$kv" in --exclude|--exclude=*|-x|-x?*|--job-name|--job-name=*|-J|-J?*|--nodelist|--nodelist=*|-w|-w?*) refuse "--sbatch-arg '$kv': for MODE=runlist the helper gives the job name and the excluded nodes itself (the job's exclude_nodes, the claimed nodes of its group and DELTA_NODE_BLOCKLIST), and nodes cannot be chosen by hand" ;; esac
    case "$kv" in --requeue*|--no-requeue*|--open-mode*) refuse "--sbatch-arg '$kv': for MODE=runlist the helper itself adds --requeue --open-mode=append on a -preempt partition with DELTA_ALLOW_PREEMPT=1 and on no other" ;; esac
  done
fi
var_of() { local kv v=""; for kv in ${VARS[@]+"${VARS[@]}"}; do case "$kv" in "$1="*) v="${kv#*=}" ;; esac; done; echo "$v"; }

# ---- the relay (R30): the late folder, MODE=relay's words, --at-start's preconditions
LATE="${DELTA_LATE_DIR:-/projects/bjup/trap/late}"
RELAY=0
if [ "$AT_START" = "1" ]; then
  [ "$DRY" = "0" ] || refuse "--at-start takes no --dry-run (it runs inside the relay job and submits nothing)"
  [ ${#SBATCH_ARGS[@]} -eq 0 ] || refuse "--at-start takes no --sbatch-arg (nothing is submitted)"
  REFUSE_WORD=mode
  case "$MODE_V" in fleet_calib|runlist) ;; *) refuse "--at-start serves MODE=fleet_calib or MODE=runlist, not '$MODE_V'" ;; esac
  REFUSE_WORD=not_in_job
  case "${SLURM_JOB_ID:-}" in ''|*[!0-9]*) refuse "--at-start runs inside the relay job: SLURM_JOB_ID is '${SLURM_JOB_ID:-}'" ;; esac
  REFUSE_WORD=where
fi
if [ "$MODE_V" = "relay" ]; then
  RELAY=1
  [ ${#SBATCH_ARGS[@]} -eq 0 ] || refuse "--sbatch-arg is not taken for MODE=relay: the helper gives the job name and the brake itself"
  for n in $VAR_NAMES; do
    case "$n" in
      MODE|RELAY_KEY|RELAY_TARGET|RELAY_STAGE|RELAY_JOB|RELAY_WAIT_S|RELAY_BRAKE_NICE) ;;
      *) refuse "$n is not a word of MODE=relay (MODE RELAY_KEY RELAY_TARGET RELAY_STAGE RELAY_JOB RELAY_WAIT_S RELAY_BRAKE_NICE): the list's own words come from its pointer at start" ;;
    esac
  done
  dup=$(printf '%s\n' $VAR_NAMES | sort | uniq -d | tr '\n' ' ')
  [ -z "$dup" ] || refuse "a word is given twice: $dup"
  R_KEY=$(var_of RELAY_KEY); R_TARGET=$(var_of RELAY_TARGET); R_STAGE=$(var_of RELAY_STAGE); R_JOB=$(var_of RELAY_JOB)
  R_WAIT=$(var_of RELAY_WAIT_S); R_BRAKE=$(var_of RELAY_BRAKE_NICE)
  [ -n "$R_KEY" ] || refuse "MODE=relay needs RELAY_KEY=<the list's key>"
  case "$R_KEY" in .*|*..*|*[!A-Za-z0-9_.-]*) refuse "RELAY_KEY='$R_KEY' is not a key (letters, digits, _ - and ., not beginning with . and without ..)" ;; esac
  case "$R_TARGET" in
    fleet_calib)
      [ -z "$R_STAGE" ] && [ -z "$R_JOB" ] || refuse "RELAY_STAGE and RELAY_JOB are for RELAY_TARGET=runlist only"
      case "$R_KEY" in *.*) refuse "RELAY_KEY='$R_KEY': a fleet list's key is its file stem (runlists/<key>.tsv), without a '.'" ;; esac
      R_NAME=trap-fleet ;;
    runlist)
      for w in "RELAY_STAGE=$R_STAGE" "RELAY_JOB=$R_JOB"; do
        case "${w#*=}" in ''|*[!A-Za-z0-9_-]*) refuse "RELAY_TARGET=runlist needs ${w%%=*} (letters, digits, _ and - only), got '${w#*=}'" ;; esac
      done
      case "$R_KEY" in dw_*".$R_JOB") ;; *) refuse "RELAY_KEY='$R_KEY': a run-list key is <list id>.<job> with a list id that begins dw_ and the job RELAY_JOB=$R_JOB" ;; esac
      R_LID="${R_KEY%.*}"
      case "$R_LID" in *.*|*[!A-Za-z0-9_-]*) refuse "RELAY_KEY='$R_KEY': the list id '$R_LID' holds a character a list id does not" ;; esac
      R_NAME="dw-${R_STAGE}-${R_JOB}" ;;
    *) refuse "MODE=relay needs RELAY_TARGET=fleet_calib or RELAY_TARGET=runlist, got '$R_TARGET'" ;;
  esac
  if [ -z "$R_WAIT" ]; then R_WAIT=300; VARS+=("RELAY_WAIT_S=300"); fi
  case "$R_WAIT" in *[!0-9]*) refuse "RELAY_WAIT_S='$R_WAIT' must be a whole number of seconds" ;; 0?*) refuse "RELAY_WAIT_S='$R_WAIT': write it without a leading zero" ;; esac
  [ "${#R_WAIT}" -le 4 ] && [ "$R_WAIT" -le 900 ] || refuse "RELAY_WAIT_S=$R_WAIT is more than 900 s (the wait covers file visibility only)"
  if [ -z "$R_BRAKE" ]; then R_BRAKE=20000; VARS+=("RELAY_BRAKE_NICE=20000"); fi
  case "$R_BRAKE" in *[!0-9]*) refuse "RELAY_BRAKE_NICE='$R_BRAKE' must be a whole number" ;; 0*) refuse "RELAY_BRAKE_NICE='$R_BRAKE' must be more than 0, written without a leading zero" ;; esac
  [ "${#R_BRAKE}" -le 10 ] && [ "$R_BRAKE" -le 2147483645 ] || refuse "RELAY_BRAKE_NICE=$R_BRAKE is more than Slurm's largest nice, 2147483645"
  VARS+=("DELTA_LATE_DIR=$LATE")
fi
relay_live_check() {   # relay_live_check KEY WHAT: refuses when late/relays.tsv holds a relay of KEY that squeue lists live, or one of id UNKNOWN
  local f="$LATE/relays.tsv" ids sq live
  [ -f "$f" ] || return 0
  ids=$(tr -d '\r' < "$f" | awk -F'\t' -v k="$1" '$1 !~ /^#/ && $2 == k { print $3 }' | tr '\n' ' ')
  [ -n "${ids// /}" ] || return 0
  case " $ids " in *" UNKNOWN "*) refuse "$2: $f holds a relay of key '$1' whose job id could not be read (UNKNOWN): it may be queued; read squeue -u \$USER first" ;; esac
  command -v squeue >/dev/null 2>&1 || refuse "$2: squeue is not on the PATH, so the relays of key '$1' ($ids) cannot be checked"
  sq=$(squeue -h -u "${USER:-$(id -un)}" -o '%i|%T' 2>&1) || refuse "$2: squeue could not be read, so the relays of key '$1' ($ids) cannot be checked: $(echo "$sq" | head -2 | tr '\n' ' ')"
  live=$(printf '%s\n' "$sq" | tr -d '\r' | awk -F'|' -v ids=" $ids " 'index(ids, " " $1 " ") && $2 ~ /^(PENDING|CONFIGURING|RUNNING|COMPLETING|SUSPENDED|REQUEUED|REQUEUE_HOLD|REQUEUE_FED|RESIZING|STOPPED|SIGNALING|STAGE_OUT)$/ { printf "%s(%s) ", $1, $2 }')
  [ -z "$live" ] || refuse "$2: key '$1' has a live relay: $live(from $f); release it (bash slurm/relay_ctl.sh) or cancel it, never both a relay and a submission"
}

# ---- the job id and the record row (every path)
read_jobid() {   # read_jobid SBATCH_STDOUT PARTITION LIMIT: JOBID from the last non-empty line (up to ";"); UNKNOWN and return 1 when unreadable
  local last
  last=$(printf '%s\n' "$1" | grep -v '^[[:space:]]*$' | tail -1 | tr -d '\r')
  JOBID="${last%%;*}"; JOBID="${JOBID//[[:space:]]/}"
  case "$JOBID" in
    ''|*[!0-9]*)
      echo "sbatch answered '$last' on its last line, which cannot be read as a job id: THE JOB MAY BE QUEUED; look with: squeue -u \$USER" >&2
      echo "the submission is recorded with the id UNKNOWN (partition $2, limit $3)" >&2
      JOBID=UNKNOWN; return 1 ;;
  esac
  return 0
}
vars_txt() {   # the VAR=VALUE words as recorded (a value with spaces in double quotes)
  local kv t=""
  for kv in ${VARS[@]+"${VARS[@]}"}; do
    case "$kv" in *[[:space:]]*) kv="${kv%%=*}=\"${kv#*=}\"" ;; esac
    t="$t${t:+ }$kv"
  done
  printf '%s' "$t"
}
record_row() {   # record_row JOBID PARTITION LIMIT GRES ESTIMATE VARS_TXT EXTRA_COLS: one row of submissions.tsv
  local commit rec="${DELTA_WORK:-/work/nvme/bjup/trap}/logs"
  commit=$(commit_of)
  if mkdir -p "$rec" 2>/dev/null && [ -d "$rec" ] && [ -w "$rec" ]; then
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s%s\n' "$(date +%Y-%m-%dT%H:%M:%S%z)" "$1" "$2" "$3" "$4" "$5" \
      "$6" "$TOP" "$commit" "$7" >> "$rec/submissions.tsv" \
      && echo "recorded in $rec/submissions.tsv" || echo "note: the record could not be written to $rec/submissions.tsv"
  else
    echo "note: $rec cannot be created or written here, so this submission is not recorded in submissions.tsv"
  fi
}

# ---- the PAIR path (MODE=fleet_pair_smoke|fleet_pair_run with two partitions): limits, charge, the two submissions
pair_num() {   # pair_num NAME DEFAULT [DIGITS]: the word's value, else this shell's (sbatch passes it to the jobs), else the default; a
               # whole number without a leading zero and of at most DIGITS (7) digits; refuses otherwise (call as X=$(pair_num ..) || exit 2).
               # An empty DEFAULT and no value: prints nothing (the job's own default applies)
  local v; v=$(var_of "$1"); [ -n "$v" ] || v="${!1:-}"; [ -n "$v" ] || v="$2"
  [ -n "$v" ] || [ -n "$2" ] || return 0
  case "$v" in ''|*[!0-9]*) refuse "$1='$v' must be a whole number" ;; 0?*) refuse "$1='$v': write it without a leading zero" ;; esac
  [ "${#v}" -le "${3:-7}" ] || refuse "$1='$v' has more than ${3:-7} digits"
  echo "$v"
}
pair_num_in() {   # pair_num_in NAME LOW HIGH: a FLEET_PAIR_* number the jobs read (word, else this shell) within LOW..HIGH (HIGH - : no top)
  local v; v=$(pair_num "$1" "") || exit 2
  [ -n "$v" ] || return 0
  [ "$v" -ge "$2" ] || refuse "$1=$v is less than $2"
  [ "$3" = "-" ] || [ "$v" -le "$3" ] || refuse "$1=$v is more than $3"
}
pair_nums_check() {   # every FLEET_PAIR_* number the jobs read: a whole number, and the bounds that keep a TERM path inside KillWait 30 s
  local kv n
  pair_num_in FLEET_PAIR_TERM_S 1 12; pair_num_in FLEET_PAIR_STOP_WAIT_TERM_S 1 10; pair_num_in FLEET_PAIR_CMD_TIMEOUT_S 1 30
  pair_num_in FLEET_PAIR_LOOP_CMD_T 1 8; pair_num_in FLEET_PAIR_LEAD_POLL_S 1 -; pair_num_in FLEET_PAIR_START_RETRY_S 0 -
  pair_num_in FLEET_PAIR_FIND_POLL_S 1 -; pair_num_in FLEET_PAIR_UNKNOWN_READS 1 -; pair_num_in FLEET_PAIR_UNKNOWN_WAIT_S 1 -
  pair_num_in FLEET_PAIR_MARKER_WAIT_S 1 -; pair_num_in FLEET_PAIR_PROBE_POLL_S 1 -; pair_num_in FLEET_PAIR_RELEASE_TRIES 1 -
  pair_num_in FLEET_PAIR_POLL_S 1 -
  # a FLEET_PAIR_* word this helper does not know would be passed to the jobs and read by nobody: refused (a typing error)
  for kv in ${VARS[@]+"${VARS[@]}"}; do
    n="${kv%%=*}"
    case "$n" in
      FLEET_PAIR_*) case "$n" in
          FLEET_PAIR_BRAKE_NICE|FLEET_PAIR_WAIT_S|FLEET_PAIR_GRACE_S|FLEET_PAIR_POLL_S|FLEET_PAIR_LEAD_POLL_S|FLEET_PAIR_GONE_READS|\
          FLEET_PAIR_START_RETRY_S|FLEET_PAIR_EARLY_WAIT_S|FLEET_PAIR_LEAD_SLACK_S|FLEET_PAIR_TERM_S|FLEET_PAIR_STOP_WAIT_TERM_S|\
          FLEET_PAIR_CMD_TIMEOUT_S|FLEET_PAIR_FIND_POLL_S|FLEET_PAIR_UNKNOWN_READS|FLEET_PAIR_UNKNOWN_WAIT_S|FLEET_PAIR_MARKER_WAIT_S|\
          FLEET_PAIR_PROBE_POLL_S|FLEET_PAIR_RELEASE_TRIES|FLEET_PAIR_LOOP_CMD_T|FLEET_PAIR_REUSE_LEAD) ;;
          *) refuse "$n is not a FLEET_PAIR_* word the pair jobs read" ;;
        esac ;;
    esac
  done
}
pair_reuse_checks() {   # FLEET_PAIR_REUSE_LEAD: this user's braked pending lead, no partner queued or running; its pair.txt agrees
  local st n out live pt
  case "$REUSE" in ''|*[!0-9]*) refuse "FLEET_PAIR_REUSE_LEAD='$REUSE' is not a job id" ;; esac
  command -v squeue >/dev/null 2>&1 && command -v scontrol >/dev/null 2>&1 || refuse "squeue and scontrol are needed to check lead $REUSE"
  pair_is_lead_job "$REUSE" || refuse "job $REUSE is not a $PAIR_LEAD_NAME job of $(pair_user) (or scontrol could not read it)"
  st=$(pair_job_state "$REUSE")
  [ "${st%%|*}" = "pending" ] || refuse "lead $REUSE is '${st%%|*}' (state|reason|priority ${st#*|}): a new partner is only for a pending lead that is not held"
  pt="$(pair_folder "$REUSE")/pair.txt"
  [ -f "$pt" ] || refuse "lead $REUSE has no pair.txt ($pt)"
  PW_BRAKE=$(pair_kv "$pt" brake_nice); n=$(pair_nice_get "$REUSE" || echo unreadable)
  [ -n "$PW_BRAKE" ] && [ "$n" = "$PW_BRAKE" ] || refuse "lead $REUSE has nice '$n', not the brake '${PW_BRAKE:-?}' of its pair.txt (brake it first: bash slurm/fleet_pair_ctl.sh brake $REUSE)"
  out=$(pair_cmd squeue -h -u "$(pair_user)" -o '%i|%j|%k|%T' 2>/dev/null) || refuse "squeue could not be read, so the partners of lead $REUSE cannot be listed"
  # only live states: squeue may still list a partner that ended less than MinJobAge (300 s) ago
  live=$(printf '%s\n' "$out" | tr -d '\r' | awk -F'|' -v c="pair-$REUSE" '$3 == c && $4 ~ /^(PENDING|CONFIGURING|RUNNING|COMPLETING|SUSPENDED|REQUEUED|REQUEUE_HOLD|REQUEUE_FED|RESIZING|STOPPED|SIGNALING|STAGE_OUT)$/ { printf "%s(%s) ", $1, $4 }')
  [ -z "$live" ] || refuse "a partner of lead $REUSE is queued or running: $live"
  [ "$(pair_kv "$pt" lead_partition)" = "$P0" ] && [ "$(pair_kv "$pt" partner_partition)" = "$P1" ] \
    || refuse "lead $REUSE was submitted for $(pair_kv "$pt" lead_partition)+$(pair_kv "$pt" partner_partition), not $PARTITION"
  [ "$(pair_kv "$pt" lead_limit)" = "$LIMIT" ] || refuse "lead $REUSE has the limit $(pair_kv "$pt" lead_limit) (pair.txt), not $LIMIT"
}
pair_limits() {   # Sec. 5 step 2: the lead's limit with the slack, the early wait, the partner's limit; a reused lead checked (step 11)
  # shellcheck disable=SC1091
  source "$TOP/slurm/fleet_pair_common.sh" > /dev/null || refuse "slurm/fleet_pair_common.sh could not be loaded"
  PW_SLACK=$(pair_num FLEET_PAIR_LEAD_SLACK_S 600) || exit 2
  PW_EARLY=$(pair_num FLEET_PAIR_EARLY_WAIT_S 300) || exit 2
  PW_WAIT=$(pair_num FLEET_PAIR_WAIT_S 86400) || exit 2
  [ "$PW_WAIT" -le 172800 ] || refuse "FLEET_PAIR_WAIT_S=$PW_WAIT is more than 172800 s (48:00:00, the longest partner limit)"
  PW_BRAKE=$(pair_num FLEET_PAIR_BRAKE_NICE 100000 10) || exit 2
  [ "$PW_BRAKE" -gt 0 ] || refuse "FLEET_PAIR_BRAKE_NICE must be more than 0"
  [ "${#PW_BRAKE}" -le 10 ] && [ "$PW_BRAKE" -le 2147483645 ] || refuse "FLEET_PAIR_BRAKE_NICE=$PW_BRAKE is more than Slurm's largest nice, 2147483645"
  # the grace (and one partner poll in which the lead may still claim) must leave the partner its 300 s past the lead's own limit
  # inside the 1800 s the partner's limit holds beyond the wait; a GONE needs at least two empty reads (4a)
  PW_GRACE=$(pair_num FLEET_PAIR_GRACE_S 600) || exit 2
  PW_POLL=$(pair_num FLEET_PAIR_POLL_S 60) || exit 2
  PW_GONE=$(pair_num FLEET_PAIR_GONE_READS 3) || exit 2
  [ $((PW_GRACE + PW_POLL)) -le 1500 ] || refuse "FLEET_PAIR_GRACE_S=$PW_GRACE + FLEET_PAIR_POLL_S=$PW_POLL is more than 1500 s: a lead that starts at the end of the grace would leave its partner less than 300 s past the lead's own limit (the partner's limit holds 1800 s beyond the wait)"
  [ "$PW_GONE" -ge 2 ] || refuse "FLEET_PAIR_GONE_READS=$PW_GONE: a job counts as gone only after at least 2 empty reads"
  [ "$PW_POLL" -ge 1 ] || refuse "FLEET_PAIR_POLL_S=$PW_POLL: the partner polls at least 1 s apart"
  pair_nums_check
  [ "$PW_EARLY" -le $((PW_SLACK - 240)) ] || refuse "FLEET_PAIR_EARLY_WAIT_S=$PW_EARLY is more than FLEET_PAIR_LEAD_SLACK_S - 240 = $((PW_SLACK - 240))"
  local need=$((NEED_S + HELPER_MARGIN_S + PW_SLACK)) least lt
  if [ "$need" -gt "$LIMIT_S" ]; then
    least=$(( ( (need + 299) / 300 ) * 300 )); lt=$(printf '%02d:%02d:%02d' $((least / 3600)) $(((least % 3600) / 60)) $((least % 60)))
    refuse "the time limit $LIMIT (${LIMIT_S}s) of the lead is too short for the plan: ${PLANNED_S}s planned + ${MARGIN_S}s margin + ${HELPER_MARGIN_S}s + ${PW_SLACK}s slack (FLEET_PAIR_LEAD_SLACK_S) = ${need}s; the smallest limit that passes is $lt"
  fi
  P_LIMIT_S=$(( ( (LIMIT_S + PW_WAIT + 1800 + 299) / 300 ) * 300 ))
  [ "$P_LIMIT_S" -le 172800 ] || refuse "the partner's limit would be ${P_LIMIT_S}s (lead ${LIMIT_S}s + FLEET_PAIR_WAIT_S ${PW_WAIT}s + 1800s, rounded up to 5 minutes), more than 48:00:00"
  P_LIMIT=$(pair_fmt_limit "$P_LIMIT_S")
  REUSE=$(var_of FLEET_PAIR_REUSE_LEAD)
  [ -z "$REUSE" ] || pair_reuse_checks
  echo "pair limits: lead $LIMIT (${LIMIT_S}s) >= ${PLANNED_S}s planned + ${MARGIN_S}s margin + ${HELPER_MARGIN_S}s + ${PW_SLACK}s slack = ${need}s; partner ${LIMIT_S}s + ${PW_WAIT}s wait + 1800s = $((LIMIT_S + PW_WAIT + 1800))s, rounded up to 5 minutes: $P_LIMIT (${P_LIMIT_S}s); early wait ${PW_EARLY}s <= slack - 240 = $((PW_SLACK - 240))s; brake --nice=$PW_BRAKE"
}
pair_charge() {   # Sec. 5 step 3: each job for its own GPUs, hours and factor; the sum (a reused lead: the partner only)
  local h0 h1
  F0=$(factor_of "$P0"); F1=$(factor_of "$P1"); FACTOR="$F0+$F1"
  h0=$(awk -v s="$LIMIT_S" 'BEGIN { printf "%.4f", s / 3600 }'); h1=$(awk -v s="$P_LIMIT_S" 'BEGIN { printf "%.4f", s / 3600 }')
  W0=$(awk -v g="$NGPU0" -v s="$LIMIT_S" -v f="$F0" 'BEGIN { printf "%.2f", g * s / 3600 * f }')
  W1=$(awk -v g="$NGPU1" -v s="$P_LIMIT_S" -v f="$F1" 'BEGIN { printf "%.2f", g * s / 3600 * f }')
  if [ -n "$REUSE" ]; then
    WORST="$W1"
    echo "worst-case charge: partner $P1 $NGPU1 GPUs x $h1 h x factor $F1 = $W1; total $WORST GPU hours (a new partner of lead $REUSE)"
  else
    WORST=$(awk -v a="$W0" -v b="$W1" 'BEGIN { printf "%.2f", a + b }')
    echo "worst-case charge: lead $P0 $NGPU0 GPUs x $h0 h x factor $F0 = $W0 + partner $P1 $NGPU1 GPUs x $h1 h x factor $F1 = $W1; total $WORST GPU hours"
  fi
}
pair_words() {   # the words every pair job gets from the helper (after the caller's, so that they win)
  echo "FLEET_PAIR_LEAD_PARTITION=$P0 FLEET_PAIR_PARTNER_PARTITION=$P1 FLEET_PAIR_LEAD_LIMIT_S=$LIMIT_S FLEET_PAIR_PARTNER_LIMIT_S=$P_LIMIT_S FLEET_PAIR_WAIT_S=$PW_WAIT FLEET_PAIR_BRAKE_NICE=$PW_BRAKE"
}
pair_run_lead() {   # pair_run_lead FLAG...: the lead's sbatch line
  # shellcheck disable=SC2046
  env DELTA_PARTITION="$P0" DELTA_PARTITION_1="$P1" DELTA_TIME_LIMIT="$LIMIT" ${VARS[@]+"${VARS[@]}"} $(pair_words) FLEET_PAIR_ROLE=lead \
    sbatch "$@" "${PAIR_LEAD_C[@]}" slurm/fleet_pair_lead.sbatch
}
pair_run_partner() {   # pair_run_partner LEAD_ID FLAG...: the partner's sbatch line, marked --comment=pair-<lead>
  local lead="$1"; shift
  # shellcheck disable=SC2046
  env DELTA_PARTITION="$P1" DELTA_PARTITION_1="$P1" DELTA_TIME_LIMIT="$P_LIMIT" ${VARS[@]+"${VARS[@]}"} $(pair_words) FLEET_PAIR_ROLE=partner \
    FLEET_PAIR_LEAD_JOB="$lead" sbatch "$@" "${PAIR_PARTNER_C[@]}" --comment="pair-$lead" slurm/fleet_pair_partner.sbatch
}
pair_estimate() {   # pair_estimate WHAT OUTPUT: prints the scheduler's line; sets EST
  local l; l=$(echo "$2" | grep -m1 'to start at' || echo "$2" | head -1)
  echo "scheduler's estimate ($1): $l"
  EST=$(echo "$l" | sed -n 's/.*to start at \([^ ]*\).*/\1/p'); [ -n "$EST" ] || EST="no estimate"
}
pair_stop() { echo "STOP: $*" >&2; exit 1; }
pair_preflight_signal() {   # a HUP, INT or TERM during the pre-flight: the brake set once more (bounded), then the lines to act on
  trap '' HUP INT TERM
  local got; got=$(PAIR_CMD_T=10 pair_nice_set "$PF_ID" "$PW_BRAKE") || true
  echo "preflight_signal=brake_read_${got:-unreadable}" >> "$(pair_folder "$PF_ID")/pair.txt" 2>/dev/null
  echo "!!!!!!!! THE PRE-FLIGHT OF LEAD $PF_ID WAS INTERRUPTED: the brake was set again and reads '${got:-unreadable}' (want $PW_BRAKE) !!!!!!!!" >&2
  echo "STOP: the partner is NOT submitted; read it: bash slurm/fleet_pair_ctl.sh status $PF_ID; brake it by hand: bash slurm/fleet_pair_ctl.sh brake $PF_ID; or cancel it: scancel $PF_ID" >&2
  exit 1
}
rm_err() { [ "$err" = /dev/null ] || rm -f "$err"; }   # never /dev/null (err falls back to it when mktemp fails)
pair_submit() {   # Sec. 5 steps 4 to 12
  local out err lead id got est_l est_p pt now lead_words partner_words st
  command -v sbatch >/dev/null 2>&1 || refuse "sbatch is not on the PATH"
  PAIR_LEAD_C=(--account="$DELTA_ACCOUNT" --partition="$P0" --gres="$G0" --nodes=1 --ntasks=1 --exclusive --mem=0 --time="$LIMIT" --nice="$PW_BRAKE")
  PAIR_PARTNER_C=(--account="$DELTA_ACCOUNT" --partition="$P1" --gres="$G1" --nodes=1 --ntasks=1 --exclusive --mem=0 --time="$P_LIMIT")
  lead="${REUSE:-<lead job id>}"
  [ -n "$REUSE" ] || echo "sbatch command (lead): sbatch [--test-only|--parsable] ${PAIR_LEAD_C[*]} slurm/fleet_pair_lead.sbatch   (environment: DELTA_PARTITION=$P0 DELTA_PARTITION_1=$P1 DELTA_TIME_LIMIT=$LIMIT ${VARS[*]-} $(pair_words) FLEET_PAIR_ROLE=lead)"
  echo "sbatch command (partner): sbatch [--test-only|--parsable] ${PAIR_PARTNER_C[*]} --comment=pair-$lead slurm/fleet_pair_partner.sbatch   (environment: DELTA_PARTITION=$P1 DELTA_PARTITION_1=$P1 DELTA_TIME_LIMIT=$P_LIMIT ${VARS[*]-} $(pair_words) FLEET_PAIR_ROLE=partner FLEET_PAIR_LEAD_JOB=$lead)"
  [ -n "$REUSE" ] || echo "pre-flight on the lead after its submission: scontrol update JobId=$lead Nice=0; scontrol show job $lead -o (must read Nice=0); scontrol update JobId=$lead Nice=$PW_BRAKE; scontrol show job $lead -o (must read Nice=$PW_BRAKE)"
  # ---- 4. --test-only for both
  est_l=""
  if [ -z "$REUSE" ]; then
    out=$(pair_run_lead --test-only 2>&1) || { echo "$out" >&2; refuse "sbatch --test-only failed for the lead"; }
    pair_estimate lead "$out"; est_l="$EST"
  fi
  out=$(pair_run_partner "${REUSE:-0}" --test-only 2>&1) || { echo "$out" >&2; refuse "sbatch --test-only failed for the partner"; }
  pair_estimate partner "$out"; est_p="$EST"
  lead_words="$(vars_txt)${VARS[0]+ }FLEET_PAIR_ROLE=lead"
  if [ "$DRY" = "1" ]; then
    echo "dry run: nothing submitted"
    [ -n "$REUSE" ] || record_row DRY-RUN "$P0" "$LIMIT" "$G0" "$est_l" "$lead_words" ""
    record_row DRY-RUN "$P1" "$P_LIMIT" "$G1" "$est_p" "$(vars_txt)${VARS[0]+ }FLEET_PAIR_ROLE=partner FLEET_PAIR_LEAD_JOB=${REUSE:-DRY-RUN}" ""
    return 0
  fi
  mkdir -p logs 2>/dev/null || true
  err=$(mktemp 2>/dev/null) || err=/dev/null
  if [ -z "$REUSE" ]; then
    # ---- 5. the lead, braked; its nice read back
    out=$(pair_run_lead --parsable 2>"$err") || { cat "$err" >&2; echo "$out" >&2; echo "sbatch failed (the lead); nothing was submitted" >&2; rm_err; exit 1; }
    [ "$err" = /dev/null ] || { [ ! -s "$err" ] || cat "$err" >&2; : > "$err"; }
    if ! read_jobid "$out" "$P0" "$LIMIT"; then record_row "$JOBID" "$P0" "$LIMIT" "$G0" "$est_l" "$lead_words" ""; rm_err; exit 1; fi
    id="$JOBID"; echo "submitted job $id (the lead, --nice=$PW_BRAKE)"
    record_row "$id" "$P0" "$LIMIT" "$G0" "$est_l" "$lead_words" ""
    local try=1; got=$(pair_nice_get "$id" || echo unreadable)
    while [ "$got" = "unreadable" ] && [ "$try" -lt 3 ]; do sleep "${FLEET_PAIR_READ_RETRY_S:-5}"; got=$(pair_nice_get "$id" || echo unreadable); try=$((try + 1)); done
    [ "$got" = "$PW_BRAKE" ] || { rm_err; pair_stop "the lead $id reads nice '$got', not the brake $PW_BRAKE: the partner is NOT submitted and nothing is cancelled; to remove the lead: scancel $id"; }
    # ---- 7. the pair folder, before the pre-flight and before the partner exists
    PAIR_DIR=$(pair_folder "$id"); pt="$PAIR_DIR/pair.txt"
    mkdir -p "$PAIR_DIR" 2>/dev/null && : > "$PAIR_DIR/events.log" \
      && { echo "lead_job=$id"; echo "lead_partition=$P0"; echo "partner_partition=$P1"; echo "lead_limit=$LIMIT"; echo "partner_limit=$P_LIMIT"
           echo "brake_nice=$PW_BRAKE"; echo "wait_s=$PW_WAIT"; echo "submitted=$(date +%Y-%m-%dT%H:%M:%S%z)"; echo "commit=$(commit_of)"; } > "$pt" \
      || { rm_err; pair_stop "the pair folder $PAIR_DIR cannot be written: the partner is NOT submitted; the lead $id is braked; to remove it: scancel $id"; }
    echo "pair folder: $PAIR_DIR"
    # ---- 6. the pre-flight: the brake released and set again from here, each read back. A HUP, INT or TERM in it (a dropped ssh
    # session, Ctrl-C) sets the brake again once and says what to do
    PF_ID="$id"; trap 'pair_preflight_signal' HUP INT TERM
    if got=$(pair_nice_set "$id" 0); then echo "preflight_release=ok read=$got" >> "$pt"; echo "pre-flight: Nice=0 read back $got"
    else
      echo "preflight_release=failed read=$got" >> "$pt"; rm_err
      if [ "$got" = "unreadable" ]; then
        echo "!!!!!!!! THE LEAD $id MAY NOT BE BRAKED: scontrol update JobId=$id Nice=0 was sent and its nice could not be read back !!!!!!!!" >&2
        pair_stop "the partner is NOT submitted; read the nice (scontrol show job $id -o) and brake it by hand: bash slurm/fleet_pair_ctl.sh brake $id; or cancel it: scancel $id"
      fi
      pair_stop "the brake cannot be released by this user on this cluster (scontrol update JobId=$id Nice=0 read back '$got'): the partner is NOT submitted; the lead $id stays braked and harmless; to remove it: scancel $id"
    fi
    if got=$(pair_nice_set "$id" "$PW_BRAKE"); then echo "preflight_rebrake=ok read=$got" >> "$pt"; echo "pre-flight: Nice=$PW_BRAKE read back $got"
    else
      echo "preflight_rebrake=failed read=$got" >> "$pt"; rm_err
      echo "!!!!!!!! THE LEAD $id IS NOT BRAKED (Nice=$PW_BRAKE read back '$got'): it can start without a partner !!!!!!!!" >&2
      trap - HUP INT TERM
      pair_stop "the partner is NOT submitted; cancel the lead now: scancel $id (or brake it by hand: bash slurm/fleet_pair_ctl.sh brake $id)"
    fi
    trap - HUP INT TERM
    # the class the jobs will read: a braked lead that squeue shows as held (priority 0 or JobHeld*) would end its partner with
    # pair_lead_held after its whole queue wait
    st=$(pair_job_state "$id"); echo "preflight_class=$st" >> "$pt"; echo "pre-flight: the braked lead reads class|state|reason|priority $st"
    case "${st%%|*}" in
      held) rm_err; pair_stop "the braked lead $id reads as held ($st): the partner would end at once with pair_lead_held; the partner is NOT submitted; to remove the lead: scancel $id" ;;
      pending) ;;
      *) echo "NOTE: the braked lead $id reads '${st%%|*}' ($st), not pending; the partner is submitted; read it with: bash slurm/fleet_pair_ctl.sh status $id" >&2 ;;
    esac
  else
    id="$REUSE"; PAIR_DIR=$(pair_folder "$id"); pt="$PAIR_DIR/pair.txt"
  fi
  # ---- 8. the partner, tied to the lead
  partner_words="$(vars_txt)${VARS[0]+ }FLEET_PAIR_ROLE=partner FLEET_PAIR_LEAD_JOB=$id"
  out=$(pair_run_partner "$id" --parsable 2>"$err") || {
    cat "$err" >&2; echo "$out" >&2; rm_err
    pair_stop "sbatch failed for the partner of lead $id; nothing is cancelled; the lead stays queued and braked; to submit only a partner for it: the same command with FLEET_PAIR_REUSE_LEAD=$id; to remove it: scancel $id"; }
  [ "$err" = /dev/null ] || { [ ! -s "$err" ] || cat "$err" >&2; rm -f "$err"; }
  # ---- 9. the record
  now=$(date +%Y-%m-%dT%H:%M:%S%z)
  if ! read_jobid "$out" "$P1" "$P_LIMIT"; then
    record_row "$JOBID" "$P1" "$P_LIMIT" "$G1" "$est_p" "$partner_words" ""
    echo "partner_job=UNKNOWN submitted=$now" >> "$pt"; exit 1
  fi
  echo "submitted job $JOBID (the partner of lead $id)"
  record_row "$JOBID" "$P1" "$P_LIMIT" "$G1" "$est_p" "$partner_words" ""
  echo "partner_job=$JOBID submitted=$now" >> "$pt"
  return 0
}
commit_of() {   # the commit of this copy (COMMIT file, else git, else unknown)
  local c=""
  if [ -f "$TOP/COMMIT" ]; then c=$(tr -d '\r' < "$TOP/COMMIT" | grep -m1 -v '^[[:space:]]*$'); fi
  [ -n "$c" ] || c=$(git -C "$TOP" rev-parse HEAD 2>/dev/null) || c=""
  echo "${c:-unknown}"
}

# ---- 1. where, who
TOP="$PWD"
[ -f "$TOP/slurm/delta_job.sbatch" ] && [ -f "$TOP/slurm/delta_common.sh" ] || refuse "run this from the top of the repository copy (no slurm/delta_job.sbatch here: $TOP)"
sb=$(env | grep '^SBATCH_' | cut -d= -f1 | tr '\n' ' ')
[ -z "$sb" ] || refuse "SBATCH_* variables are set ($sb): they override the lines of the job script; unset them"
[ -n "${DELTA_ACCOUNT:-}" ] || refuse "DELTA_ACCOUNT is not set in the environment"
case "$DELTA_ACCOUNT" in *-gpu) ;; *) refuse "DELTA_ACCOUNT='$DELTA_ACCOUNT' does not end in -gpu: only the GPU account may be billed" ;; esac
case " $VAR_NAMES " in *" MODE "*) ;; *) refuse "MODE is not among the variables (MODE=b0_env|b0_tp|b0_cost|c0|runlist)" ;; esac
JOB_SCRIPT=slurm/delta_job.sbatch; case "$MODE_V" in fleet_*) JOB_SCRIPT=slurm/fleet_job.sbatch ;; esac   # the FLEET job (slurm/fleet_common.sh)
if [ "$RELAY" = "1" ]; then JOB_SCRIPT=slurm/relay_job.sbatch; [ -f "$TOP/$JOB_SCRIPT" ] || refuse "MODE=relay needs $JOB_SCRIPT in this tree ($TOP)"; fi
HET=0; case "$PARTITION" in *+*) HET=1 ;; esac      # the MIXED fleet: one heterogeneous job of two whole nodes (slurm/fleet_hetjob.sbatch)
PAIR=0      # the MIXED fleet as two ordinary jobs (slurm/fleet_pair_lead.sbatch, slurm/fleet_pair_partner.sbatch): the same two partitions
case "$HET:$MODE_V" in
  1:fleet_het_smoke|1:fleet_het_run) JOB_SCRIPT=slurm/fleet_hetjob.sbatch ;;
  1:fleet_pair_smoke|1:fleet_pair_run) JOB_SCRIPT=slurm/fleet_pair_lead.sbatch; PAIR=1 ;;
  1:*) refuse "a heterogeneous shape ('$PARTITION') runs MODE=fleet_het_smoke or fleet_het_run only, not '$MODE_V'" ;;
  0:fleet_het_*) refuse "MODE=$MODE_V is the mixed fleet: give the two partitions as the first argument, e.g. gpuA100x4+gpuA40x4" ;;
  0:fleet_pair_*) refuse "MODE=$MODE_V is the mixed fleet as a pair of jobs: give the two partitions as the first argument, e.g. gpuA100x4+gpuA40x4" ;;
esac
if [ "$PAIR" = "1" ]; then
  [ ${#SBATCH_ARGS[@]} -eq 0 ] || refuse "--sbatch-arg is not taken for the pair path: the helper gives both sbatch lines itself"
  for n in $VAR_NAMES; do
    case "$n" in
      FLEET_PAIR_ROLE|FLEET_PAIR_LEAD_JOB|FLEET_PAIR_MODE|FLEET_PAIR_LEAD_PARTITION|FLEET_PAIR_PARTNER_PARTITION|FLEET_PAIR_LEAD_LIMIT_S|\
      FLEET_PAIR_PARTNER_LIMIT_S|FLEET_PROBE_WAIT_S|FLEET_SHARE|FLEET_PROBE_FILE|FLEET_GO_FILE|FLEET_STOP_FILE|FLEET_EP_FILE|FLEET_FAIL_FILE|\
      FLEET_STOPPED_FILE|FLEET_DEAD_FILE|FLEET_REMOTE_READY_FILE|FLEET_REMOTE_FAIL_FILE|FLEET_REMOTE_DEAD_FILE|FLEET_ENDPOINTS)
        refuse "$n is set by the helper or by the pair jobs themselves, not as a VAR=VALUE word" ;;
      DELTA_WORK)
        refuse "DELTA_WORK is taken from this shell for the pair path (the helper makes the pair folder under it before either job runs), not as a VAR=VALUE word: export it instead" ;;
    esac
  done
fi
[ "$HET" = "0" ] || [ ${#SBATCH_ARGS[@]} -eq 0 ] || refuse "--sbatch-arg is not taken for a heterogeneous job: an argument would apply to one component only"
gres_of() {   # gres_of BASE_PARTITION: the GPU request of a whole node, empty for a name this helper does not know
  case "$1" in gpuA100x4) echo "gpu:nvidia_a100:4" ;; gpuA40x4) echo "gpu:nvidia_a40:4" ;; gpuA100x8) echo "gpu:nvidia_a100:8" ;; gpuH200x8) echo "gpu:h200:8" ;; esac
}
PLAN_PART="$PARTITION"
if [ "$HET" = "1" ]; then
  P0="${PARTITION%%+*}"; P1="${PARTITION#*+}"
  case "$P1" in *+*) refuse "'$PARTITION': a heterogeneous job of this helper has exactly two components" ;; esac
  for p in "$P0" "$P1"; do
    case "$p" in *-interactive|*-preempt) refuse "partition '$p' is refused for the mixed fleet: two whole nodes that are not preempted (no -interactive, no -preempt)" ;; esac
    [ -n "$(gres_of "$p")" ] || refuse "partition '$p' is not one this helper knows (gpuA100x4, gpuA40x4, gpuA100x8, gpuH200x8)"
  done
  G0=$(gres_of "$P0"); G1=$(gres_of "$P1"); NGPU0="${G0##*:}"; NGPU1="${G1##*:}"
  PLAN_PART="$P0"
fi

# ---- 2. partition, GPU request, limit
REFUSE_WORD=partition
base="$PARTITION"; kind=""
[ "$HET" = "0" ] || base="$P0"
case "$PARTITION" in
  *-interactive) base="${PARTITION%-interactive}"; kind=interactive ;;
  *-preempt) base="${PARTITION%-preempt}"; kind=preempt ;;
esac
case "$base" in
  gpuA100x4) GRES="gpu:nvidia_a100:4" ;;
  gpuA40x4)  GRES="gpu:nvidia_a40:4" ;;
  gpuA100x8) GRES="gpu:nvidia_a100:8" ;;
  gpuH200x8) GRES="gpu:h200:8" ;;
  *) refuse "partition '$PARTITION' is not one this helper knows (gpuA100x4, gpuA40x4, gpuA100x8, gpuH200x8, each also -interactive or -preempt)" ;;
esac
NGPU="${GRES##*:}"
case "$LIMIT" in
  [0-9]:[0-5][0-9]:[0-5][0-9]|[0-9][0-9]:[0-5][0-9]:[0-5][0-9]) ;;
  *) refuse "the time limit '$LIMIT' is not HH:MM:SS" ;;
esac
IFS=: read -r lh lm ls <<< "$LIMIT"
LIMIT_S=$((10#$lh * 3600 + 10#$lm * 60 + 10#$ls))
[ "$LIMIT_S" -gt 0 ] || refuse "the time limit is zero"
if [ "$RELAY" = "1" ] && [ -n "$kind" ]; then refuse "partition '$PARTITION': a relay waits braked in the queue of a base partition (no -interactive, no -preempt)"; fi
if [ "$AT_START" = "1" ]; then
  [ "${SLURM_JOB_PARTITION:-}" = "$PARTITION" ] || refuse "this job runs on partition '${SLURM_JOB_PARTITION:-}', the list's words name '$PARTITION'"
  REFUSE_WORD=time_limit
  # shellcheck disable=SC1091
  source "$TOP/slurm/fleet_pair_common.sh" > /dev/null || refuse "slurm/fleet_pair_common.sh could not be loaded"
  AT_TL=$(pair_job_field "$SLURM_JOB_ID" TimeLimit) || refuse "scontrol show job $SLURM_JOB_ID could not be read, so the job's time limit is not known"
  AT_TL_S=$(pair_secs "$AT_TL")
  case "$AT_TL_S" in ''|*[!0-9]*) refuse "the job's time limit '$AT_TL' (scontrol) cannot be read as a time" ;; esac
  [ "$AT_TL_S" -eq "$LIMIT_S" ] || refuse "the job's Slurm time limit $AT_TL (${AT_TL_S}s) does not equal the list's limit $LIMIT (${LIMIT_S}s) (R30 as amended: it must equal it)"
  echo "at start: slurm limit $AT_TL (${AT_TL_S}s) equals list limit $LIMIT (${LIMIT_S}s)"
  REFUSE_WORD=partition
fi
if [ "$kind" = "interactive" ] && [ "$LIMIT_S" -gt 3600 ]; then refuse "an -interactive partition takes at most 01:00:00, not $LIMIT"; fi
if [ "$kind" = "preempt" ]; then
  case "$MODE_V" in fleet_*) refuse "partition '$PARTITION' is a -preempt partition: a fleet job does not run there (slurm/fleet_job.sbatch refuses it at its start; a requeue would start every engine again)" ;; esac
  allow=0
  for kv in ${VARS[@]+"${VARS[@]}"}; do [ "$kv" = "DELTA_ALLOW_PREEMPT=1" ] && allow=1; done
  [ "$allow" = "1" ] || refuse "partition '$PARTITION' is a -preempt partition: a job there can be stopped and run again; give DELTA_ALLOW_PREEMPT=1 among the variables to accept that"
fi

# ---- 3. the plan, with the job's own code
sha_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum < "$1" | cut -c1-64; else shasum -a 256 < "$1" | cut -c1-64; fi; }
HELPER_MARGIN_S=60
REFUSE_WORD=plan; [ "$MODE_V" != "runlist" ] || REFUSE_WORD=runlist
if [ "$MODE_V" = "runlist" ]; then
  # ---- 3r. the run list: everything that can be known on the login node, before a queue wait is spent
  RL_FILE=$(var_of RUNLIST); RL_SHA=$(var_of RUNLIST_SHA256); RL_JOB=$(var_of RUNLIST_JOB); RL_TREE=$(var_of TREE_SHA256)
  [ -n "$RL_FILE" ] || refuse "MODE=runlist needs RUNLIST=<path of the list, relative to the repository top>"
  [ -n "$RL_JOB" ] || refuse "MODE=runlist needs RUNLIST_JOB=<name of the job of the list>"
  case "$RL_FILE" in /*|*\\*) refuse "RUNLIST='$RL_FILE' must be a path relative to the repository top" ;; esac
  case "/$RL_FILE/" in */../*) refuse "RUNLIST='$RL_FILE' must not contain '..'" ;; esac
  [ -f "$TOP/$RL_FILE" ] || refuse "RUNLIST='$RL_FILE' is not a file of this repository copy ($TOP)"
  echo "$RL_SHA" | grep -Eq '^[0-9a-f]{64}$' || refuse "MODE=runlist needs RUNLIST_SHA256=<the 64 hex digits of the list file's sha256>"
  if [ -n "$RL_TREE" ]; then echo "$RL_TREE" | grep -Eq '^[0-9a-f]{64}$' || refuse "TREE_SHA256='$RL_TREE' is not 64 lower-case hex digits"; fi
  RL_PY="${DELTA_SUBMIT_PY:-}"
  if [ -z "$RL_PY" ]; then for c in python3 python; do command -v "$c" >/dev/null 2>&1 && { RL_PY="$c"; break; }; done; fi
  [ -n "$RL_PY" ] || refuse "no python3 on this node for slurm/delta/runlist.py (set DELTA_SUBMIT_PY)"
  rl() { "$RL_PY" -I "$TOP/slurm/delta/runlist.py" "$@"; }
  got=$(sha_of "$TOP/$RL_FILE")
  [ "$got" = "$RL_SHA" ] || refuse "the sha256 of $RL_FILE is $got, RUNLIST_SHA256 is $RL_SHA"
  v=$(rl validate "$TOP/$RL_FILE" --repo "$TOP" 2>&1) || refuse "the run list is not valid: $(echo "$v" | head -5 | tr '\n' ' ')"
  rl_plan=$(rl plan "$TOP/$RL_FILE" "$RL_JOB" --repo "$TOP" 2>&1) || refuse "the list has no job '$RL_JOB': $(echo "$rl_plan" | tail -2 | tr '\n' ' ')"
  PLANNED_S=$(echo "$rl_plan" | sed -n 's/.*planned_s=\([0-9][0-9]*\).*/\1/p')
  MARGIN_S=$(echo "$rl_plan" | sed -n 's/.*margin_s=\([0-9][0-9]*\).*/\1/p')
  RL_LIMIT=$(echo "$rl_plan" | sed -n 's/.*time_limit=\([0-9:]*\) .*/\1/p')
  RL_LIMIT_S=$(echo "$rl_plan" | sed -n 's/.*time_limit_s=\([0-9][0-9]*\).*/\1/p')
  for n in "$PLANNED_S" "$MARGIN_S" "$RL_LIMIT_S"; do case "$n" in ''|*[!0-9]*) refuse "the plan of the list could not be read from: $rl_plan" ;; esac; done
  [ "$LIMIT_S" = "$RL_LIMIT_S" ] || refuse "the time limit $LIMIT (${LIMIT_S}s) is not the list's limit for job $RL_JOB: $RL_LIMIT (${RL_LIMIT_S}s)"
  rl_h() { rl header "$TOP/$RL_FILE" --repo "$TOP" 2>/dev/null | awk -F'\t' -v k="$1" '$1 == k { print substr($0, length(k) + 2); exit }'; }
  RL_PIN=$(rl_h pin)
  fam=$(rl_h cell.partition_family)
  [ "$base" = "$fam" ] || refuse "partition '$PARTITION' is of the family '$base', the list is for '$fam'"
  rl_bad=""
  if [ -z "$RL_TREE" ] && [ "$RL_PIN" = "strict" ]; then rl_bad="$rl_bad TREE_SHA256 is not given (the list's pin is strict)."; fi
  tc_out=$("$RL_PY" -I "$TOP/slurm/delta/verify_tree.py" "$TOP" ${RL_TREE:+--expect-manifest-sha256 "$RL_TREE"} 2>&1) \
      || rl_bad="$rl_bad The tree differs from its MANIFEST.sha256, or the manifest is not TREE_SHA256 ($(echo "$tc_out" | grep -E '^(files_listed|manifest_sha256_match|MISSING|CHANGED|EXTRA)|verify_tree' | head -4 | tr '\n' ' '))."
  # the environments, with the job's own code: the submission's VAR=VALUE words exported (so that DELTA_ENV_ENGINE, DELTA_ENV_GEN, DELTA_HF_HOME
  # and the other variables are what the job will see), the variables the list owns refused as the job refuses them (a refusal here costs no
  # queue wait), the header's settings applied (MODEL and HF_REVISION first: hf_snapshot.txt lists the snapshots of the header's model), then
  # record_environment and the three hashes. A refusal of the job's own code exits 2 and says why on stderr.
  env_err=$(mktemp 2>/dev/null) || env_err=/dev/null
  env_rc=0
  env_obs=$( (
    export REPO_DIR="$TOP" DELTA_PARTITION="$PARTITION" DELTA_TIME_LIMIT="$LIMIT" DELTA_ACCOUNT
    for kv in ${VARS[@]+"${VARS[@]}"}; do export "$kv"; done
    # shellcheck disable=SC1091
    source "$TOP/slurm/delta_common.sh" >/dev/null || exit 1
    DELTA_TOOL_PY="$RL_PY"
    JOB_DIR=$(mktemp -d) || exit 1
    cp "$TOP/$RL_FILE" "$JOB_DIR/runlist.jsonl" || exit 1
    delta_rl_tool header "$JOB_DIR/runlist.jsonl" > "$JOB_DIR/runlist_header.txt" || exit 1
    DELTA_RL_ID=$(delta_rl_h list_id); DELTA_RL_STATE="$RESULTS_ROOT/runlist_state/$DELTA_RL_ID"
    delta_rl_validate_vars
    delta_rl_pin_rules           # the marker root and the timing knobs of a strict list (they need the header's pin)
    delta_rl_apply_header > /dev/null
    record_environment > /dev/null 2>&1
    echo "state_dir $DELTA_RL_STATE"
    for f in pip_freeze_sglang pip_freeze_swapp hf_snapshot; do echo "$f $([ -f "$JOB_DIR/$f.txt" ] && sha_of "$JOB_DIR/$f.txt" || echo missing)"; done
    rm -rf "$JOB_DIR"
  ) 2>"$env_err" ) || env_rc=$?
  if [ "$env_rc" -eq 2 ]; then
    env_msg=$(tr '\n' ' ' < "$env_err" | cut -c1-900); rm -f "$env_err"
    refuse "the job would refuse this submission before it starts (nothing was submitted; this costs no queue wait): $env_msg"
  elif [ "$env_rc" -ne 0 ]; then rl_bad="$rl_bad The environments could not be read on this node."; fi
  [ "$env_err" = /dev/null ] || rm -f "$env_err"
  echo "marker folder of this list: $(echo "$env_obs" | awk '$1 == "state_dir" { print $2 }')"
  for f in pip_freeze_sglang pip_freeze_swapp hf_snapshot; do
    want=$(rl_h "env.${f}_sha256"); have=$(echo "$env_obs" | awk -v k="$f" '$1 == k { print $2 }')
    [ "$want" = "$have" ] || rl_bad="$rl_bad $f.txt is ${have:-unreadable} here, the list expects $want."
  done
  # the checks format /2 adds to the job check, with the job's own function (runlist.py list-check): set_paths_exist, start_gate_files, fill_reproduces
  lc_rc=0; lc_out=$(rl list-check "$TOP/$RL_FILE" "$RL_JOB" --repo "$TOP" 2>&1) || lc_rc=$?
  if [ "$lc_rc" -eq 1 ]; then refuse "the list checks of format /2 could not be made: $(echo "$lc_out" | head -3 | tr '\n' ' ')"
  elif [ "$lc_rc" -ne 0 ]; then rl_bad="$rl_bad The checks of format /2 differ: $(echo "$lc_out" | grep '^MISMATCH' | cut -c1-400 | tr '\n' ' ')"; fi
  if [ -n "$rl_bad" ]; then
    if [ "$RL_PIN" = "strict" ]; then refuse "the list's pin is strict and:$rl_bad Nothing was submitted; this costs no queue wait."; fi
    echo "note: the list's pin is '$RL_PIN': the job records these differences and goes on:$rl_bad"
  fi
  # ---- 3r2. the job name, the nodes to exclude, the duplicate guard (design B.2 step 1)
  RL_STAGE=$(rl_h stage); RL_FORMAT=$(rl_h format)
  case "$RL_STAGE" in ''|*[!A-Za-z0-9_-]*) refuse "the list's stage '$RL_STAGE' cannot be a part of a job name (letters, digits, _ and - only)" ;; esac
  case "$RL_JOB" in *[!A-Za-z0-9_-]*) refuse "the job name '$RL_JOB' cannot be a part of a Slurm job name (letters, digits, _ and - only)" ;; esac
  case "$(rl_h list_id)" in dcal_*|dw_*) RL_NEWTEST=1 ;; *) RL_NEWTEST=0 ;; esac
  if [ "$RL_NEWTEST" = "1" ]; then
    JOB_NAME="dw-${RL_STAGE}-${RL_JOB}"           # a new test of the paper (list_id dcal_* or dw_*): never a cb name, no freeze word, no cell B blocklist
    RL_REGISTERED=0
  elif [ "$RL_PIN" = "record" ] || [ "$RL_STAGE" = "c0r" ] || [ "$RL_STAGE" = "shakedown" ]; then
    JOB_NAME="cb0-${RL_STAGE}-${RL_JOB}"          # an instrument, shakedown or rehearsal job: it never locks the cell
    RL_REGISTERED=0
  else
    RL_REGISTERED=1
    FREEZE_C="${DELTA_FREEZE_COMMIT:-}"
    echo "$FREEZE_C" | grep -Eq '^[0-9a-f]{12,40}$' || refuse "a registered list (pin strict, stage '$RL_STAGE') needs DELTA_FREEZE_COMMIT in the environment: the commit of the Freeze tag, 12 to 40 lower-case hex digits (the job name carries its first 12)"
    # a REHEARSAL list (list_id begins with cellb_rh_) takes this same branch but never carries the registered prefix: R-LOCK and the collector count cb-*
    case "$(rl_h list_id)" in
      cellb_rh_*) JOB_NAME="cbr-${RL_STAGE}-${FREEZE_C:0:12}-${RL_JOB}" ;;
      *)          JOB_NAME="cb-${RL_STAGE}-${FREEZE_C:0:12}-${RL_JOB}" ;;
    esac
  fi
  # the nodes: the job's exclude_nodes, every claimed node of its group (format /2), the blocklist file
  meta=$(rl job-meta "$TOP/$RL_FILE" "$RL_JOB" --repo "$TOP" 2>&1) || refuse "the job's node rules could not be read: $(echo "$meta" | head -2 | tr '\n' ' ')"
  RL_GROUP=$(echo "$meta" | awk -F'\t' '$1 == "node_group" { print $2 }'); RL_EXCL_LIST=$(echo "$meta" | awk -F'\t' '$1 == "exclude_nodes" { print $2 }')
  EXCL_ALL=""
  if [ -n "$RL_EXCL_LIST" ] && [ "$RL_EXCL_LIST" != "-" ]; then EXCL_ALL=$(echo "$RL_EXCL_LIST" | tr ',' '\n'); fi
  CLAIMS=""
  if [ "$RL_FORMAT" = "delta_run_list/2" ] && [ -n "$RL_GROUP" ] && [ "$RL_GROUP" != "-" ]; then
    case "$RL_GROUP" in *[!A-Za-z0-9_-]*) refuse "the node group '$RL_GROUP' is not a folder name" ;; esac
    STATE_DIR=$(echo "$env_obs" | awk '$1 == "state_dir" { print $2 }')
    [ -n "$STATE_DIR" ] || refuse "the marker folder could not be read, so the claimed nodes of group '$RL_GROUP' cannot be listed"
    CLAIM_DIR="$(dirname "$STATE_DIR")/_nodes/$RL_GROUP"
    if [ -d "$CLAIM_DIR" ]; then
      CLAIMS=$(ls -1 "$CLAIM_DIR" 2>/dev/null) || refuse "the claimed nodes of group '$RL_GROUP' ($CLAIM_DIR) cannot be listed"
      for c in $CLAIMS; do case "$c" in *[!A-Za-z0-9_-]*|'') refuse "the claim folder $CLAIM_DIR holds an entry that is not a node name: '$c'" ;; esac; done
      EXCL_ALL="$EXCL_ALL
$CLAIMS"
    fi
  fi
  # the blocklist (design N5, B.2 step 1): for a REGISTERED /2 list (pin strict, stage not c0r or shakedown) the file prereg/cellb/records/blocklist.json of
  # THE TREE BEING SUBMITTED is read and its absence or an unreadable content is a refusal (an empty list is a valid file); DELTA_NODE_BLOCKLIST, when
  # set, names one more file of the same form. The sha256 of the tree's file goes to submissions.tsv.
  BL_PY='import json, re, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as e:
    print("cannot read %s: %s" % (sys.argv[1], e), file=sys.stderr); sys.exit(1)
if not (isinstance(d, list) and all(isinstance(x, str) and re.match(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z", x) for x in d)):
    print("%s is not a JSON list of node names" % sys.argv[1], file=sys.stderr); sys.exit(1)
print("\n".join(d))'
  read_blocklist() {   # read_blocklist FILE WHAT: the node names, one per line; refuses when the file cannot be read or is not a list of node names
    local out
    out=$("$RL_PY" -I -c "$BL_PY" "$1" 2>&1 | tr -d '\r'; exit "${PIPESTATUS[0]}") || refuse "$2 ($1) is unreadable or not a JSON list of node names: $(echo "$out" | head -2 | tr '\n' ' ')"
    printf '%s' "$out"
  }
  BLOCK=""; BL_SHA="-"
  if [ "$RL_REGISTERED" = "1" ] && [ "$RL_FORMAT" = "delta_run_list/2" ]; then
    BL_FILE="$TOP/prereg/cellb/records/blocklist.json"
    [ -f "$BL_FILE" ] || refuse "a registered list is submitted with the blocklist of the tree (prereg/cellb/records/blocklist.json, a JSON list of node names, [] when there is none): $BL_FILE does not exist"
    BLOCK=$(read_blocklist "$BL_FILE" "the blocklist of the tree") || exit 2      # refuse ran in the substitution's subshell: its exit status is passed on
    BL_SHA=$(sha_of "$BL_FILE")
  fi
  if [ -n "${DELTA_NODE_BLOCKLIST:-}" ]; then
    EXTRA_BLOCK=$(read_blocklist "$DELTA_NODE_BLOCKLIST" "DELTA_NODE_BLOCKLIST") || exit 2
    BLOCK="$BLOCK
$EXTRA_BLOCK"
  fi
  EXCL_ALL="$EXCL_ALL
$BLOCK"
  EXCLUDE=$(printf '%s\n' "$EXCL_ALL" | grep -v '^[[:space:]]*$' | sort -u | paste -sd, -) || EXCLUDE=""
  CL_TXT=-; [ -z "$CLAIMS" ] || CL_TXT=$(echo "$CLAIMS" | paste -sd, -)
  BL_TXT=-; BLOCK=$(printf '%s\n' "$BLOCK" | grep -v '^[[:space:]]*$' || true); [ -z "$BLOCK" ] || BL_TXT=$(echo "$BLOCK" | paste -sd, -)
  echo "job name: $JOB_NAME; excluded nodes: ${EXCLUDE:--} (from the job: ${RL_EXCL_LIST:--}; claimed in group ${RL_GROUP:--}: $CL_TXT; blocklist: $BL_TXT, file sha256 $BL_SHA)"
  if [ "$AT_START" = "1" ]; then
    AT_NODE="${SLURMD_NODENAME:-$(hostname -s 2>/dev/null)}"
    REFUSE_WORD=node_excluded
    if printf '%s\n' "$EXCL_ALL" | tr -d '\r' | grep -Fxq -- "$AT_NODE"; then refuse "this node '$AT_NODE' is among the excluded nodes of the job ($EXCLUDE)"; fi
    REFUSE_WORD=runlist
  fi
  # the duplicate guard: a pending or running job of this user with the same name is this list's job again
  [ "$AT_START" = "0" ] || REFUSE_WORD=duplicate
  command -v squeue >/dev/null 2>&1 || refuse "squeue is not on the PATH: the duplicate guard cannot read the queue"
  if [ "$AT_START" = "1" ]; then   # a started relay carries the name itself: its own id is skipped
    sq=$(squeue -h -u "${USER:-$(id -un)}" -o '%i|%j' 2>&1) || refuse "squeue could not be read, so the duplicate guard cannot run: $(echo "$sq" | head -2 | tr '\n' ' ')"
    sq=$(printf '%s\n' "$sq" | tr -d '\r' | awk -F'|' -v me="$SLURM_JOB_ID" 'index($0, "|") == 0 { print; next } $1 != me { print substr($0, length($1) + 2) }')
  else
  sq=$(squeue -h -u "${USER:-$(id -un)}" -o %j 2>&1) || refuse "squeue could not be read, so the duplicate guard cannot run: $(echo "$sq" | head -2 | tr '\n' ' ')"
  fi
  if printf '%s\n' "$sq" | tr -d '\r' | grep -Fxq -- "$JOB_NAME"; then
    refuse "a pending or running job of ${USER:-$(id -un)} is already named '$JOB_NAME' (this list and job): a second one would run the same runs on another node; cancel it first if it is to be replaced"
  fi
  REFUSE_WORD=runlist
  NEED_S="$PLANNED_S"      # the list's planned seconds hold its own margin
  echo "time budget: need ${NEED_S}s (mode runlist incl. margin ${MARGIN_S}s; planned ${PLANNED_S}s), limit ${LIMIT_S}s; the helper keeps ${HELPER_MARGIN_S}s more for the job's start"
  if [ $((NEED_S + HELPER_MARGIN_S)) -gt "$LIMIT_S" ]; then
    refuse "job $RL_JOB plans ${PLANNED_S}s and the list's limit is ${LIMIT_S}s: the job needs ${HELPER_MARGIN_S}s more than the plan for its start; the list needs a longer time limit"
  fi
elif [ "$RELAY" = "1" ]; then
  # ---- 3x. a relay: its own need is the pointer wait; the list's plan is checked at start (--at-start, from the pointed tree)
  PLANNED_S="$R_WAIT"; MARGIN_S=60; NEED_S=$((PLANNED_S + MARGIN_S))
  echo "time budget: need ${NEED_S}s (mode relay: wait ${R_WAIT}s + 60s; the list's own plan is checked at start by --at-start), limit ${LIMIT_S}s; the helper keeps ${HELPER_MARGIN_S}s more for the job's start"
  [ $((NEED_S + HELPER_MARGIN_S)) -le "$LIMIT_S" ] || refuse "the time limit $LIMIT (${LIMIT_S}s) is shorter than the relay's wait ${R_WAIT}s + 120s"
  [ -d "$LATE" ] || refuse "the late folder $LATE (DELTA_LATE_DIR) does not exist: the lead makes it once (mkdir -p $LATE/claims $LATE/log)"
  [ ! -e "$LATE/claims/$R_KEY" ] || refuse "key '$R_KEY' has a claim ($LATE/claims/$R_KEY): its list has been started by a relay"
  ptrs=$(ls -1a "$LATE" 2>/dev/null | tr -d '\r' | awk -v p="$R_KEY.ptr" -v t=".$R_KEY.tmp" 'substr($0, 1, length(p)) == p || $0 == t' | tr '\n' ' ')
  [ -z "$ptrs" ] || refuse "key '$R_KEY' already has a pointer file in $LATE: $ptrs(a relay is submitted before its pointer, never after)"
  relay_live_check "$R_KEY" "a second relay for one key"
  if [ "$R_TARGET" = "runlist" ]; then
    command -v squeue >/dev/null 2>&1 || refuse "squeue is not on the PATH: the duplicate guard cannot read the queue"
    sq=$(squeue -h -u "${USER:-$(id -un)}" -o %j 2>&1) || refuse "squeue could not be read, so the duplicate guard cannot run: $(echo "$sq" | head -2 | tr '\n' ' ')"
    if printf '%s\n' "$sq" | tr -d '\r' | grep -Fxq -- "$R_NAME"; then
      refuse "a pending or running job of ${USER:-$(id -un)} is already named '$R_NAME': a relay would run the same list job twice"
    fi
  fi
  JOB_NAME="$R_NAME"; EXCLUDE=""; BL_SHA="-"
  echo "relay: key $R_KEY, target $R_TARGET, job name $JOB_NAME, brake --nice=$R_BRAKE, wait ${R_WAIT}s, late folder $LATE"
else
# delta_common.sh only defines functions and defaults when it is sourced (the job runs delta_main). A subshell keeps its set -u, its
# exports and a refusal of its own (a bad DELTA_ENGINE exits) away from this script.
plan_all=$( (
  export REPO_DIR="$TOP" DELTA_PARTITION="$PLAN_PART" DELTA_TIME_LIMIT="$LIMIT" DELTA_ACCOUNT
  for kv in ${VARS[@]+"${VARS[@]}"}; do export "$kv"; done
  if [ "$HET" = "1" ]; then
    # the job of component 0 counts its own GPUs as local engines and component 1's engines as endpoints (placeholders here: only
    # their number enters the plan); the job itself learns the endpoints from component 1's probe
    export DELTA_PARTITION_1="$P1"
    : "${FLEET_N:=$NGPU0}"; : "${FLEET_N_1:=$NGPU1}"; export FLEET_N FLEET_N_1
    FLEET_ENDPOINTS=""; i=0; while [ "$i" -lt "$FLEET_N_1" ]; do FLEET_ENDPOINTS="$FLEET_ENDPOINTS${FLEET_ENDPOINTS:+ }component1:$((20000 + i))"; i=$((i + 1)); done
    export FLEET_ENDPOINTS
    # the pair path: the lead runs the heterogeneous job's component 0 under the het mode name (the jobs map it the same way)
    if [ "$PAIR" = "1" ]; then case "$MODE" in fleet_pair_smoke) MODE=fleet_het_smoke ;; fleet_pair_run) MODE=fleet_het_run ;; esac; export MODE; fi
  fi
  # shellcheck disable=SC1091
  case "$MODE" in fleet_*) source "$TOP/slurm/fleet_common.sh" >/dev/null || exit 1 ;; *) source "$TOP/slurm/delta_common.sh" >/dev/null || exit 1 ;; esac
  # a fleet job's own RADIX refusals (fleet_radix_problem of slurm/fleet_common.sh): the value, and a calibration list's "# job:" line
  case "$MODE" in fleet_*) why=$(fleet_radix_problem) || { echo "FLEET_RADIX_REFUSED: $why"; exit 4; }; echo "FLEET_RADIX_IN_FORCE=$RADIX" ;; esac
  # FLEET_CALIB_SALT (MODE=fleet_calib only; slurm/fleet_common.sh fleet_calib_salt_problem): refused here as the job refuses it
  case "$MODE" in fleet_*) why=$(fleet_calib_salt_problem) || { echo "FLEET_SALT_REFUSED: $why"; exit 4; }; echo "FLEET_CALIB_SALT_IN_FORCE=${FLEET_CALIB_SALT:-}" ;; esac
  # FLEET_KV_TOKENS against a calibration list's "# job:" line (slurm/fleet_common.sh fleet_kv_problem): refused here as the job refuses it
  case "$MODE" in fleet_*) why=$(fleet_kv_problem) || { echo "FLEET_KV_REFUSED: $why"; exit 4; } ;; esac
  # FLEET_CALIB_SALT against a calibration list's "# job:" line (slurm/fleet_common.sh fleet_salt_line_problem): refused here as the job refuses it
  case "$MODE" in fleet_*) why=$(fleet_salt_line_problem) || { echo "FLEET_SALTLINE_REFUSED: $why"; exit 4; } ;; esac
  case "$MODE" in fleet_*) why=$(fleet_hicache_problem) || { echo "FLEET_HICACHE_REFUSED: $why"; exit 4; } ;; esac
  ids=""; i=0; while [ "$i" -lt "$NGPU" ]; do ids="$ids${ids:+,}$i"; i=$((i + 1)); done
  DELTA_GPU_IDS="$ids"
  case "$MODE" in b0_env|b0_tp|b0_cost|c0|fleet_smoke|fleet_run|fleet_calib|fleet_het_smoke|fleet_het_run) ;; *) echo "MODE must be b0_env|b0_tp|b0_cost|c0|runlist|fleet_smoke|fleet_run|fleet_calib|fleet_het_smoke|fleet_het_run, got '$MODE'" >&2; exit 3 ;; esac
  if [ "$MODE" = "b0_tp" ]; then
    [ -n "$TP_LIST" ] || { echo "TP_LIST is empty" >&2; exit 3; }
    for t in $TP_LIST; do
      case "$t" in 1|2|4) ;; *) echo "TP_LIST entries must be 1, 2 or 4, got '$t'" >&2; exit 3 ;; esac
      [ "$t" -le "$NGPU" ] || { echo "TP=$t needs $t GPUs, the node of '$PARTITION' has $NGPU" >&2; exit 3; }
    done
  fi
  if [ "$MODE" = "b0_cost" ]; then
    case "$COST_TP" in 1|2|4) ;; *) echo "COST_TP must be 1, 2 or 4, got '$COST_TP'" >&2; exit 3 ;; esac
    [ "$COST_TP" -le "$NGPU" ] || { echo "COST_TP=$COST_TP needs $COST_TP GPUs, the node of '$PARTITION' has $NGPU" >&2; exit 3; }
  fi
  p=$(delta_planned_s) || exit 1
  [ -n "$p" ] || { echo "the job's own arithmetic printed no plan" >&2; exit 1; }
  echo "$p $TIME_MARGIN_S"
) 2>&1 ) || {
  case "$plan_all" in *"FLEET_RADIX_REFUSED: "*) refuse "$(echo "$plan_all" | sed -n 's/^FLEET_RADIX_REFUSED: //p' | head -1)" ;; esac
  case "$plan_all" in *"FLEET_SALT_REFUSED: "*) refuse "$(echo "$plan_all" | sed -n 's/^FLEET_SALT_REFUSED: //p' | head -1)" ;; esac
  case "$plan_all" in *"FLEET_KV_REFUSED: "*) refuse "$(echo "$plan_all" | sed -n 's/^FLEET_KV_REFUSED: //p' | head -1)" ;; esac
  case "$plan_all" in *"FLEET_SALTLINE_REFUSED: "*) refuse "$(echo "$plan_all" | sed -n 's/^FLEET_SALTLINE_REFUSED: //p' | head -1)" ;; esac
  case "$plan_all" in *"FLEET_HICACHE_REFUSED: "*) refuse "$(echo "$plan_all" | sed -n 's/^FLEET_HICACHE_REFUSED: //p' | head -1)" ;; esac
  refuse "the plan of the job could not be computed: $(echo "$plan_all" | tail -3 | tr '\n' ' ')"; }
plan=$(echo "$plan_all" | tail -1)
PLANNED_S="${plan%% *}"; MARGIN_S="${plan##* }"
for n in "$PLANNED_S" "$MARGIN_S"; do
  case "$n" in ''|*[!0-9]*) refuse "the plan of the job could not be computed: $(echo "$plan_all" | tail -3 | tr '\n' ' ')" ;; esac
done
NEED_S=$((PLANNED_S + MARGIN_S))
echo "time budget: need ${NEED_S}s (mode $MODE_V incl. margin ${MARGIN_S}s; planned ${PLANNED_S}s), limit ${LIMIT_S}s; the helper keeps ${HELPER_MARGIN_S}s more for the job's start"
case "$MODE_V" in fleet_*)   # the RADIX the job will use (a word, else this shell's RADIX, else 1): printed only
  radix_v=$(echo "$plan_all" | sed -n 's/^FLEET_RADIX_IN_FORCE=//p' | tail -1)
  case "$radix_v" in 0) echo "radix: 0 (cache off)" ;; 1) echo "radix: 1 (cache on)" ;; *) echo "radix: ${radix_v:-unknown}" ;; esac ;;
esac
if [ "$MODE_V" = "fleet_calib" ]; then   # the content salt of the runs (a word, else this shell's FLEET_CALIB_SALT): printed only
  salt_v=$(echo "$plan_all" | sed -n 's/^FLEET_CALIB_SALT_IN_FORCE=//p' | tail -1)
  if [ -n "$salt_v" ]; then echo "content salt: $salt_v for every run (FLEET_CALIB_SALT)"
  else echo "content salt: the run's index in the job, 1, 2, 3, ... (FLEET_CALIB_SALT not given)"; fi
fi
[ "$PAIR" = "0" ] || pair_limits
if [ $((NEED_S + HELPER_MARGIN_S)) -gt "$LIMIT_S" ]; then
  least=$(( ( (NEED_S + HELPER_MARGIN_S + 299) / 300 ) * 300 ))
  lt=$(printf '%02d:%02d:%02d' $((least / 3600)) $(((least % 3600) / 60)) $((least % 60)))
  extra=""
  if [ "$kind" = "interactive" ] && [ "$least" -gt 3600 ]; then extra=" (that is more than the 01:00:00 an -interactive partition takes: reduce TP_LIST, SMOKE_S or COST_BUDGET_S, or use another partition)"; fi
  refuse "the time limit $LIMIT (${LIMIT_S}s) is too short for the plan: ${PLANNED_S}s planned + ${MARGIN_S}s margin + ${HELPER_MARGIN_S}s = $((NEED_S + HELPER_MARGIN_S))s; the smallest limit that passes is $lt$extra"
fi
fi   # MODE=runlist, or the bring-up modes
if [ "$RELAY" = "0" ] && [ "$AT_START" = "0" ] && [ -d "$LATE" ]; then
  # ---- 3k. the relay's late folder exists: a list whose key has a claim or a live relay is never submitted the ordinary way (R30)
  O_KEY=""
  if [ "$MODE_V" = "runlist" ]; then O_KEY="$(rl_h list_id).$RL_JOB"
  else O_FR=$(var_of FLEET_RUNS); [ -n "$O_FR" ] || O_FR="${FLEET_RUNS:-}"; if [ -n "$O_FR" ]; then O_KEY="${O_FR##*/}"; O_KEY="${O_KEY%.tsv}"; fi; fi
  if [ -n "$O_KEY" ]; then
    [ ! -e "$LATE/claims/$O_KEY" ] || refuse "the list's key '$O_KEY' has a claim ($LATE/claims/$O_KEY): a relay has started this list; it is never submitted again"
    relay_live_check "$O_KEY" "an ordinary submission of a relay's list"
  fi
fi

# ---- 4. the charge
REFUSE_WORD=charge
case "$PARTITION" in
  gpuA100x4) FACTOR=1.0 ;;           gpuA100x4-interactive) FACTOR=2.0 ;;  gpuA100x4-preempt) FACTOR=0.5 ;;
  gpuA40x4) FACTOR=0.5 ;;            gpuA40x4-interactive) FACTOR=1.0 ;;   gpuA40x4-preempt) FACTOR=0.25 ;;
  gpuA100x8) FACTOR=1.5 ;;           gpuH200x8) FACTOR=3.0 ;;
  *) FACTOR="" ;;
esac
WORST=""
factor_of() { case "$1" in gpuA100x4) echo 1.0 ;; gpuA40x4) echo 0.5 ;; gpuA100x8) echo 1.5 ;; gpuH200x8) echo 3.0 ;; esac; }
if [ "$PAIR" = "1" ]; then
  pair_charge
elif [ "$HET" = "1" ]; then
  # the heterogeneous job: each component is charged for its own GPUs at its own factor, both for the whole limit
  F0=$(factor_of "$P0"); F1=$(factor_of "$P1"); FACTOR="$F0+$F1"
  HRS=$(awk -v s="$LIMIT_S" 'BEGIN { printf "%.4f", s / 3600 }')
  W0=$(awk -v g="$NGPU0" -v s="$LIMIT_S" -v f="$F0" 'BEGIN { printf "%.2f", g * s / 3600 * f }')
  W1=$(awk -v g="$NGPU1" -v s="$LIMIT_S" -v f="$F1" 'BEGIN { printf "%.2f", g * s / 3600 * f }')
  WORST=$(awk -v a="$W0" -v b="$W1" 'BEGIN { printf "%.2f", a + b }')
  echo "worst-case charge: component 0 $P0 $NGPU0 GPUs x $HRS h x factor $F0 = $W0 + component 1 $P1 $NGPU1 GPUs x $HRS h x factor $F1 = $W1; total $WORST GPU hours"
elif [ -n "$FACTOR" ]; then
  WORST=$(awk -v g="$NGPU" -v s="$LIMIT_S" -v f="$FACTOR" 'BEGIN { printf "%.2f", g * s / 3600 * f }')
  echo "worst-case charge: $NGPU GPUs x $(awk -v s="$LIMIT_S" 'BEGIN { printf "%.4f", s / 3600 }') h x factor $FACTOR = $WORST GPU hours"
else
  echo "worst-case charge: factor not known for '$PARTITION' ($NGPU GPUs x $(awk -v s="$LIMIT_S" 'BEGIN { printf "%.4f", s / 3600 }') h before the factor)"
fi
if command -v accounts >/dev/null 2>&1; then
  aline=$(accounts 2>&1 | grep -F -m1 -- "$DELTA_ACCOUNT" || true)
  if [ -n "$aline" ]; then
    echo "accounts: $aline"
    bal=$(echo "$aline" | awk -v a="$DELTA_ACCOUNT" '{ i = index($0, a); r = substr($0, i + length(a)); if (match(r, /[0-9]+/)) print substr(r, RSTART, RLENGTH) }')
    if [ -n "$bal" ] && [ -n "$WORST" ]; then
      if awk -v b="$bal" -v w="$WORST" 'BEGIN { exit !(b + 0 < w + 0) }'; then
        refuse "the balance of $DELTA_ACCOUNT is $bal, below the worst-case charge of $WORST GPU hours of this job"
      fi
    elif [ -z "$bal" ]; then echo "accounts: no balance could be read from that line; the balance is not checked"
    else echo "accounts: the factor of '$PARTITION' is not known, so the balance is not compared with the worst case"; fi
  else
    echo "accounts: no line names $DELTA_ACCOUNT; the balance is not checked"
  fi
else
  echo "accounts: the command does not exist here; the balance is not checked"
fi

[ "$PAIR" = "0" ] || { pair_submit; exit $?; }      # the pair path: steps 5 and 6 for two jobs (pair_submit)
if [ "$AT_START" = "1" ]; then   # --at-start: no sbatch, no --test-only; one submissions.tsv row for the job that runs now
  AT_COLS=""; [ "$MODE_V" != "runlist" ] || AT_COLS=$(printf '\t%s\t%s\t%s' "$JOB_NAME" "${EXCLUDE:--}" "$BL_SHA")
  record_row "$SLURM_JOB_ID" "$PARTITION" "$LIMIT" "$GRES" "relay-start $SLURM_JOB_ID slurm_limit=$AT_TL" "$(vars_txt)" "$AT_COLS"
  echo "AT_START_OK job=$SLURM_JOB_ID partition=$PARTITION limit=$LIMIT slurm_limit=$AT_TL node=${SLURMD_NODENAME:-$(hostname -s 2>/dev/null)}"
  exit 0
fi

relay_row() {   # relay_row ID PREFLIGHT CLASS: one row of late/relays.tsv (a header line first when the file is new)
  local f="$LATE/relays.tsv"
  { [ -f "$f" ] || printf '# submitted\tkey\trelay_job\ttarget\tjob_name\tpartition\tlimit\tbrake_nice\twait_s\ttree\tcommit\tpreflight\tclass\n'
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S%z)" "$R_KEY" "$1" "$R_TARGET" "$JOB_NAME" \
      "$PARTITION" "$LIMIT" "$R_BRAKE" "$R_WAIT" "$TOP" "$(commit_of)" "$2" "$(printf '%s' "$3" | tr '|' '/')"; } >> "$f" \
    && echo "recorded in $f" || echo "!!!!!!!! the relay could not be recorded in $f: add its row by hand (key $R_KEY, job $1) !!!!!!!!" >&2
}
relay_stop() { echo "STOP: $*" >&2; exit 1; }
relay_after_sbatch() {   # the brake read back, pre-flight A (R30 item 3), the class; nothing is ever cancelled here
  local id="$JOBID" got try=1 low st
  if [ "$id" = "UNKNOWN" ]; then relay_row UNKNOWN - -; exit 1; fi
  # shellcheck disable=SC1091
  source "$TOP/slurm/fleet_pair_common.sh" > /dev/null || { relay_row "$id" brake_read:unchecked -; relay_stop "slurm/fleet_pair_common.sh could not be loaded: read the nice of relay $id by hand (scontrol show job $id -o); to remove it: scancel $id"; }
  got=$(pair_nice_get "$id" || echo unreadable)
  while [ "$got" = "unreadable" ] && [ "$try" -lt 3 ]; do sleep "${RELAY_READ_RETRY_S:-5}"; got=$(pair_nice_get "$id" || echo unreadable); try=$((try + 1)); done
  [ "$got" = "$R_BRAKE" ] || { relay_row "$id" "brake_read:$got" -; relay_stop "relay $id reads nice '$got', not the brake $R_BRAKE: submit no more relays; to remove it: scancel $id"; }
  low=$((R_BRAKE - 1))
  trap 'got=$(PAIR_CMD_T=10 pair_nice_set "$id" "$R_BRAKE") || true; relay_row "$id" "interrupted:${got:-unreadable}" -; echo "!!!!!!!! THE PRE-FLIGHT OF RELAY $id WAS INTERRUPTED: the brake was set again and reads ${got:-unreadable} (want $R_BRAKE); to remove it: scancel $id !!!!!!!!" >&2; exit 1' HUP INT TERM
  if got=$(pair_nice_set "$id" "$low"); then echo "pre-flight A: Nice=$low read back $got"
  else
    pair_nice_set "$id" "$R_BRAKE" > /dev/null || true; trap - HUP INT TERM
    relay_row "$id" "lower_failed:$got" -
    relay_stop "pre-flight A failed: scontrol update JobId=$id Nice=$low read back '$got': a user cannot lower nice here (R30 item 3: cancel this relay, scancel $id, submit no other relay; the old plan stands)"
  fi
  if got=$(pair_nice_set "$id" "$R_BRAKE"); then echo "pre-flight A: Nice=$R_BRAKE read back $got"
  else
    trap - HUP INT TERM
    relay_row "$id" "rebrake_failed:$got" -
    echo "!!!!!!!! RELAY $id IS NOT AT ITS BRAKE (Nice=$R_BRAKE read back '$got'): it may start before its pointer !!!!!!!!" >&2
    relay_stop "cancel it now: scancel $id (or set the brake by hand: scontrol update JobId=$id Nice=$R_BRAKE)"
  fi
  trap - HUP INT TERM
  st=$(pair_job_state "$id"); echo "relay class|state|reason|priority: $st"
  if [ "${st%%|*}" = "held" ]; then relay_row "$id" ok "$st"; relay_stop "relay $id reads as held ($st): a held job gains no queue age; to remove it: scancel $id"; fi
  relay_row "$id" ok "$st"
  echo "RELAY_SUBMITTED key=$R_KEY job=$id name=$JOB_NAME limit=$LIMIT nice=$R_BRAKE"
  exit "$EXIT_AFTER_RECORD"
}

# ---- 5. sbatch
command -v sbatch >/dev/null 2>&1 || refuse "sbatch is not on the PATH"
# MODE=runlist on a -preempt partition (DELTA_ALLOW_PREEMPT=1 is among the variables: step 2): the job keeps its markers, so it may be run
# again; the script's own header says --no-requeue, and these two flags are the only place that changes it
REQUEUE_ARGS=()
if [ "$MODE_V" = "runlist" ] && [ "$kind" = "preempt" ]; then REQUEUE_ARGS=(--requeue --open-mode=append); fi
NAME_ARGS=()      # MODE=runlist: the job name (it also names the log: logs/%x-%j.out) and the nodes to exclude
if [ "$MODE_V" = "runlist" ]; then
  NAME_ARGS=(--job-name="$JOB_NAME")
  [ -z "$EXCLUDE" ] || NAME_ARGS+=(--exclude="$EXCLUDE")
fi
if [ "$RELAY" = "1" ]; then NAME_ARGS=(--job-name="$JOB_NAME" --nice="$R_BRAKE"); fi
run_sbatch() {   # run_sbatch FLAG...: the one sbatch command line, test-only or real
  env DELTA_PARTITION="$PARTITION" DELTA_TIME_LIMIT="$LIMIT" ${VARS[@]+"${VARS[@]}"} \
    sbatch "$@" --account="$DELTA_ACCOUNT" --partition="$PARTITION" --gres="$GRES" --time="$LIMIT" ${NAME_ARGS[@]+"${NAME_ARGS[@]}"} ${REQUEUE_ARGS[@]+"${REQUEUE_ARGS[@]}"} ${SBATCH_ARGS[@]+"${SBATCH_ARGS[@]}"} "$JOB_SCRIPT"
}
if [ "$HET" = "1" ]; then
  # two components on one line, separated by " : " (sbatch's heterogeneous form). This command line is the ONLY place the shape of the
  # components is given: slurm/fleet_hetjob.sbatch has no "#SBATCH hetjob" line (code review pass 2). --test-only / --parsable go first
  HET_C0=(--account="$DELTA_ACCOUNT" --partition="$P0" --gres="$G0" --nodes=1 --ntasks=1 --exclusive --mem=0 --time="$LIMIT")
  HET_C1=(--account="$DELTA_ACCOUNT" --partition="$P1" --gres="$G1" --nodes=1 --ntasks=1 --exclusive --mem=0 --time="$LIMIT")
  run_sbatch() {
    env DELTA_PARTITION="$P0" DELTA_PARTITION_1="$P1" DELTA_TIME_LIMIT="$LIMIT" ${VARS[@]+"${VARS[@]}"} \
      sbatch "$@" "${HET_C0[@]}" : "${HET_C1[@]}" "$JOB_SCRIPT"
  }
  echo "sbatch command: sbatch [--test-only|--parsable] ${HET_C0[*]} : ${HET_C1[*]} $JOB_SCRIPT   (environment: DELTA_PARTITION=$P0 DELTA_PARTITION_1=$P1 DELTA_TIME_LIMIT=$LIMIT ${VARS[*]-})"
  GRES="$G0+$G1"
fi
if [ "$RELAY" = "1" ]; then
  echo "sbatch command: sbatch --parsable --account=$DELTA_ACCOUNT --partition=$PARTITION --gres=$GRES --time=$LIMIT ${NAME_ARGS[*]} $JOB_SCRIPT   (environment: DELTA_PARTITION DELTA_TIME_LIMIT ${VARS[*]-})"
fi
if [ "$MODE_V" = "runlist" ]; then
  echo "sbatch command: sbatch --parsable --account=$DELTA_ACCOUNT --partition=$PARTITION --gres=$GRES --time=$LIMIT ${NAME_ARGS[*]} ${REQUEUE_ARGS[*]-} ${SBATCH_ARGS[*]-} slurm/delta_job.sbatch   (environment: DELTA_PARTITION DELTA_TIME_LIMIT ${VARS[*]-})"
fi
est_out=$(run_sbatch --test-only 2>&1) || { echo "$est_out" >&2; refuse "sbatch --test-only failed"; }
est_line=$(echo "$est_out" | grep -m1 'to start at' || echo "$est_out" | head -1)
echo "scheduler's estimate: $est_line"
if [ "$HET" = "1" ]; then
  # the heterogeneous job must be exactly two components: an estimate with more than two "to start at" lines is refused, and the
  # operator reads the node list printed here (it must name two nodes)
  n_est=$(echo "$est_out" | grep -c 'to start at' || true)
  echo "scheduler's estimate (all lines, $n_est with a start time; must be two components on two nodes):"
  echo "$est_out" | sed 's/^/  /'
  if [ "${n_est:-0}" -gt 2 ]; then refuse "sbatch --test-only gave $n_est components with a start time; the mixed job must have exactly two"; fi
fi
ESTIMATE=$(echo "$est_line" | sed -n 's/.*to start at \([^ ]*\).*/\1/p')
[ -n "$ESTIMATE" ] || ESTIMATE="no estimate"
JOBID="DRY-RUN"; EXIT_AFTER_RECORD=0
if [ "$DRY" = "1" ]; then
  echo "dry run: nothing submitted"
else
  mkdir -p logs 2>/dev/null || true
  sub_err=$(mktemp 2>/dev/null) || sub_err=/dev/null
  # the job id is on the last non-empty line of the STANDARD OUTPUT (a warning before it, on either stream, does not matter)
  sub_out=$(run_sbatch --parsable 2>"$sub_err") || { cat "$sub_err" >&2; echo "$sub_out" >&2; echo "sbatch failed" >&2; rm -f "$sub_err"; exit 1; }
  [ "$sub_err" = /dev/null ] || { [ ! -s "$sub_err" ] || cat "$sub_err" >&2; rm -f "$sub_err"; }
  if read_jobid "$sub_out" "$PARTITION" "$LIMIT"; then echo "submitted job $JOBID"; else EXIT_AFTER_RECORD=1; fi
fi

# ---- 6. the record
EXTRA_COLS=""; [ "$MODE_V" != "runlist" ] && [ "$RELAY" = "0" ] || EXTRA_COLS=$(printf '\t%s\t%s\t%s' "$JOB_NAME" "${EXCLUDE:--}" "$BL_SHA")      # MODE=runlist: columns 10 to 12, the job name, the exclude list and the sha256 of the tree's blocklist file ("-" when the list is not a registered /2 list)
record_row "$JOBID" "$PARTITION" "$LIMIT" "$GRES" "$ESTIMATE" "$(vars_txt)" "$EXTRA_COLS"
[ "$RELAY" = "0" ] || [ "$DRY" = "1" ] || relay_after_sbatch      # MODE=relay: brake, pre-flight A, class, relays.tsv (exits)
exit "$EXIT_AFTER_RECORD"

#!/usr/bin/env bash
# The by-hand control of a PAIR of the mixed fleet, on the login node:
#   bash slurm/fleet_pair_ctl.sh status|brake|release <lead job id>
# UNPROVEN ON THE CLUSTER: tested on a PC only, with stand-ins for squeue and scontrol.
# Refuses (exit 2) unless the job is this user's trap-fleet-pair-lead job (scontrol show job: JobName=, UserId=).
#   status   the lead's class, state, reason, priority and nice now; current_partner.txt; the decided/ marker of every meeting folder;
#            the last 20 lines of events.log. For a lead that has ended (squeue answers and does not list it, scontrol cannot show it)
#            and whose pair.txt names it: the folder part only, with a line that says so.
#   release and brake print a warning when no live partner waits (release) or a partner still waits and may release again (brake).
#   brake    nice = FLEET_PAIR_BRAKE_NICE (pair.txt brake_nice, else 100000): a partner that died hard before go left the lead unbraked
#   release  nice = 0: a release that failed from inside the partner job
# brake and release act only on a lead of class pending or held (exit 2 otherwise), print the nice before and after, append an event
# with role operator to events.log, and exit 1 when the nice does not read back as asked.
set -u -o pipefail
REPO_DIR="${DELTA_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
# shellcheck disable=SC1091
source "$REPO_DIR/slurm/fleet_pair_common.sh" || { echo "cannot source slurm/fleet_pair_common.sh" >&2; exit 2; }
ctl_refuse() { echo "REFUSED: $*" >&2; exit 2; }
[ "$#" -eq 2 ] || ctl_refuse "usage: bash slurm/fleet_pair_ctl.sh status|brake|release <lead job id>"
ACTION="$1"; LEAD="$2"
case "$ACTION" in status|brake|release) ;; *) ctl_refuse "unknown action '$ACTION' (status, brake, release)" ;; esac
case "$LEAD" in ''|*[!0-9]*) ctl_refuse "'$LEAD' is not a job id" ;; esac
PAIR=$(pair_folder "$LEAD"); PAIR_ROLE=operator; PAIR_LEAD_ID="$LEAD"
ENDED=0
isl=0; pair_is_lead_job "$LEAD" || isl=$?
if [ "$isl" -ne 0 ]; then
  # status of a lead that has ended: squeue answers and no longer lists it, and its pair.txt names it: the folder part only
  if [ "$ACTION" = "status" ] && [ "$(pair_job_state "$LEAD" | cut -d'|' -f1)" = "gone" ] \
     && { tr -d '\r' < "$PAIR/pair.txt"; } 2>/dev/null | grep -qx "lead_job=$LEAD"; then ENDED=1
  elif [ "$isl" -eq 1 ]; then ctl_refuse "job $LEAD is not a $PAIR_LEAD_NAME job of $(pair_user); nothing was changed"
  else ctl_refuse "scontrol could not read job $LEAD (an unknown or ended job id, or scontrol failed or timed out); nothing was changed"; fi
fi
if [ "$ENDED" = "1" ]; then STATE="gone|-|-|-"; NICE="-"
else STATE=$(pair_job_state "$LEAD"); NICE=$(pair_nice_get "$LEAD" || echo unreadable); fi
CLASS="${STATE%%|*}"
CP_JOB=$(pair_kv "$PAIR/current_partner.txt" partner_job || true); CP_MEET=$(pair_kv "$PAIR/current_partner.txt" meet || true)

if [ "$ACTION" = "status" ]; then
  if [ "$ENDED" = "1" ]; then echo "lead $LEAD: no longer listed by squeue or scontrol (it has ended); what its pair folder holds:"
  else echo "lead $LEAD: class|state|reason|priority = $STATE; nice $NICE"; fi
  echo "pair folder: $PAIR$([ -d "$PAIR" ] || echo " (does not exist)")"
  echo "current_partner.txt: $({ tr '\n' ' ' < "$PAIR/current_partner.txt"; } 2>/dev/null || echo none)"
  for m in "$PAIR"/meet-*; do
    [ -d "$m" ] || continue
    if [ -e "$m/decided/by_lead" ]; then d="by_lead: $(tr '\n' ' ' < "$m/decided/by_lead")"
    elif [ -e "$m/decided/by_partner" ]; then d="by_partner: $(tr '\n' ' ' < "$m/decided/by_partner")"
    elif [ -d "$m/decided" ]; then d="decided/ without a marker"
    else d="nothing decided"; fi
    echo "meeting $(basename "$m"): $d"
  done
  echo "events.log (last 20 lines):"
  tail -n 20 "$PAIR/events.log" 2>/dev/null | sed 's/^/  /'
  exit 0
fi

case "$CLASS" in pending|held) ;; *) ctl_refuse "lead $LEAD is '$CLASS' ($STATE): $ACTION acts only on a pending or held lead" ;; esac
BRAKE=$(pair_kv "$PAIR/pair.txt" brake_nice || true); [ -n "$BRAKE" ] || BRAKE="$FLEET_PAIR_BRAKE_NICE"
WANT=0; [ "$ACTION" = "release" ] || WANT="$BRAKE"
echo "lead $LEAD ($STATE): nice before $NICE"
# a word on the partner: a release with no live partner lets the lead start alone; a brake is undone by a partner whose release has not
# yet read back (it retries at every poll while the lead is pending)
CP_CLASS=none; [ -z "$CP_JOB" ] || CP_CLASS=$(pair_job_state "$CP_JOB" | cut -d'|' -f1)
CP_OPEN=0; [ -z "$CP_JOB" ] || [ -d "${CP_MEET:-$PAIR/meet-$CP_JOB}/decided" ] || CP_OPEN=1
if [ "$ACTION" = "release" ] && { [ "$CP_OPEN" = "0" ] || [ "$CP_CLASS" = "gone" ] || [ "$CP_CLASS" = "none" ]; }; then
  echo "WARNING: no live partner waits for lead $LEAD (current_partner.txt: ${CP_JOB:-none}, $CP_CLASS$([ "$CP_OPEN" = "1" ] || echo ", its meeting is decided or absent")): released, it can start alone and end with pair_meet after its early wait" >&2
fi
if [ "$ACTION" = "brake" ] && [ "$CP_OPEN" = "1" ] && [ "$CP_CLASS" != "gone" ] && [ "$CP_CLASS" != "none" ]; then
  echo "NOTE: partner $CP_JOB ($CP_CLASS) still waits for lead $LEAD: if its own release has not read back yet, it releases the lead again at its next poll" >&2
fi
rc=0; got=$(pair_nice_set "$LEAD" "$WANT") || rc=1
echo "lead $LEAD: nice after ${got:-unreadable} (asked $WANT)"
pair_event "$ACTION" "by hand: nice $NICE -> ${got:-unreadable} (asked $WANT)$([ "$rc" -eq 0 ] || echo "; DID NOT READ BACK")" > /dev/null
exit "$rc"

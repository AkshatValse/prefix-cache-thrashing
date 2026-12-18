#!/usr/bin/env bash
# The lead's tool for the RELAYS of ruling R30 (relay/DESIGN.md Sec. 3 "Release", Sec. 4), run on the login node from a tree's top:
#   bash slurm/relay_ctl.sh status                        every relay of relays.tsv: state, nice, time limit, pointer, claim
#   bash slurm/relay_ctl.sh release <key> <relay id>      the pointer exists, parses and names this id; the time limit lowered to the
#                                                         list's and read back equal (else it stops, nice untouched); then Nice=0
#   bash slurm/relay_ctl.sh void <key> <relay id> <reason...>   a void pointer, then scancel only if the relay is pending
#   bash slurm/relay_ctl.sh preflight-b <relay id> <lower limit>   pre-flight B: lower a pending relay's limit once, read back
# Every step prints one plain line and is read back. Nothing is done to a job that is not in relays.tsv (column 2 key, column 3 id).
# The folder: DELTA_LATE_DIR (default /projects/bjup/trap/late). Cluster commands through slurm/fleet_pair_common.sh (under timeout).
# Exit: 0 done; 1 a step failed or did not read back (the line says which; what was done before stays); 2 refused, nothing done.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/fleet_pair_common.sh"
LATE="${DELTA_LATE_DIR:-/projects/bjup/trap/late}"; TSV="$LATE/relays.tsv"; REC=""
say() { echo "$*"; [ -z "$REC" ] || { mkdir -p "$LATE/log" && echo "$(pair_stamp) $*" >> "$REC"; } 2>/dev/null; return 0; }
refuse() { echo "REFUSED: $*" >&2; exit 2; }
rows() { [ -f "$TSV" ] && tr -d '\r' < "$TSV" | awk -F'\t' '$0 !~ /^#/ && NF >= 3 { print $2 "\t" $3 }'; }
in_tsv() { rows | awk -F'\t' -v k="$1" -v j="$2" '(k == "" || $1 == k) && $2 == j { f = 1 } END { exit !f }'; }
is_id() { case "$1" in ''|*[!0-9]*) return 1 ;; esac; }
ptr_field() { tr -d '\r' < "$1" | sed -n "s/^$2=//p" | head -1; }
ptr_check() {   # ptr_check FILE KEY ID: empty output = a full pointer for this key and id; else the reason
  local f="$1" n names
  [ -f "$f" ] || { echo "no pointer $f"; return; }
  ! LC_ALL=C grep -q $'\r' "$f" || { echo "a CR byte in the pointer"; return; }
  names=$(sed 's/=.*//' "$f")
  while IFS= read -r n; do case "$n" in relay_format|key|relay_job|tree|commit|tree_sha256|list|list_sha256|job_line|written) ;;
    *) echo "field '$n' unknown (or void)"; return ;; esac; done <<< "$names"
  [ "$(printf '%s\n' "$names" | sort | uniq -d)" = "" ] || { echo "a field twice"; return; }
  [ "$(ptr_field "$f" relay_format)" = "1" ] || { echo "relay_format is not 1"; return; }
  [ "$(ptr_field "$f" key)" = "$2" ] || { echo "key is '$(ptr_field "$f" key)', not $2"; return; }
  [ "$(ptr_field "$f" relay_job)" = "$3" ] || { echo "relay_job is '$(ptr_field "$f" relay_job)', not $3"; return; }
  for n in tree commit tree_sha256 list list_sha256 job_line written; do [ -n "$(ptr_field "$f" "$n")" ] || { echo "field '$n' missing"; return; }; done
  [ -n "$(pair_secs "$(ptr_field "$f" job_line | awk '{ print $2 }')")" ] || { echo "job_line has no readable limit"; return; }
}
ptr_kind() {   # none | void | full | bad (for status)
  local f="$LATE/$1.ptr"
  [ -f "$f" ] || { echo none; return; }
  grep -q '^void=' "$f" && { echo void; return; }
  [ -z "$(ptr_check "$f" "$1" "$(ptr_field "$f" relay_job)")" ] && echo full || echo bad
}
state_of() { pair_job_state "$1" | awk -F'|' '{ print $2 }'; }

cmd="${1:-}"; [ "$#" -ge 1 ] && shift
case "$cmd" in
status)
  [ -f "$TSV" ] || refuse "no $TSV"
  rows | while IFS=$'\t' read -r key id; do
    if ! is_id "$id"; then echo "RELAY key=$key job=$id state=no-id"; continue; fi
    echo "RELAY key=$key job=$id state=$(pair_job_state "$id") nice=$(pair_nice_get "$id" || echo unreadable) limit=$(pair_job_field "$id" TimeLimit || echo unreadable) pointer=$(ptr_kind "$key") claim=$([ -d "$LATE/claims/$key" ] && echo yes || echo no)"
  done ;;
release)
  [ "$#" -eq 2 ] && is_id "$2" || refuse "usage: release <key> <relay id>"
  key="$1"; id="$2"; in_tsv "$key" "$id" || refuse "no row of $TSV has key $key and relay $id"
  REC="$LATE/log/$key.$id.release.txt"; P="$LATE/$key.ptr"
  [ ! -e "$LATE/claims/$key" ] || { say "NOT RELEASED: claimed: $LATE/claims/$key exists ($(tr '\n' ' ' < "$LATE/claims/$key/info.txt" 2>/dev/null)); nice NOT changed"; exit 1; }
  why=$(ptr_check "$P" "$key" "$id"); [ -z "$why" ] || { say "NOT RELEASED: pointer: $why"; exit 1; }
  want=$(ptr_field "$P" job_line | awk '{ print $2 }'); ws=$(pair_secs "$want")
  say "release: pointer ok: $P sha256=$(sha256sum "$P" | cut -c1-64) list limit=$want"
  st=$(state_of "$id"); [ "$st" = "PENDING" ] || { say "NOT RELEASED: relay $id is '$st', not PENDING"; exit 1; }
  cur=$(pair_job_field "$id" TimeLimit); cs=$(pair_secs "$cur")
  [ -n "$cs" ] || { say "NOT RELEASED: the relay's time limit cannot be read ('$cur')"; exit 1; }
  cant="this key cannot be released: void it (bash slurm/relay_ctl.sh void $key $id <reason>) and send its list the ordinary way; nice NOT changed"
  if [ "$cs" -lt "$ws" ]; then say "NOT RELEASED: the relay's limit $cur is below the list's $want (a limit cannot be raised); $cant"; exit 1
  elif [ "$cs" -gt "$ws" ]; then
    pair_cmd scontrol update JobId="$id" TimeLimit="$want" >/dev/null 2>&1; rc=$?
    back=$(pair_job_field "$id" TimeLimit); bs=$(pair_secs "$back")
    [ "$bs" = "$ws" ] || { say "NOT RELEASED: limit not lowered to $want (scontrol rc=$rc, read back '$back'); $cant"; exit 1; }
    say "release: limit lowered $cur -> $want (read back $back)"
  else say "release: limit already the list's $cur"; fi
  got=$(pair_nice_set "$id" 0) || { say "NOT RELEASED: Nice=0 read back '$got' (the limit step above stands)"; exit 1; }
  say "release: Nice=0 read back $got"
  say "RELEASED key=$key job=$id limit=$(pair_job_field "$id" TimeLimit) nice=$got" ;;
void)
  [ "$#" -ge 3 ] && is_id "$2" || refuse "usage: void <key> <relay id> <reason...>"
  key="$1"; id="$2"; shift 2; reason=$(printf '%s' "$*" | tr '\r\n' '  ')
  in_tsv "$key" "$id" || refuse "no row of $TSV has key $key and relay $id"
  REC="$LATE/log/$key.$id.release.txt"; P="$LATE/$key.ptr"; T="$LATE/.$key.tmp"
  body=$(printf 'relay_format=1\nkey=%s\nrelay_job=%s\nvoid=%s' "$key" "$id" "$reason")
  printf '%s\n' "$body" > "$T" && mv -f "$T" "$P" || { say "NOT VOIDED: the pointer could not be written ($P)"; exit 1; }
  [ "$(cat "$P")" = "$body" ] || { say "NOT VOIDED: the pointer read back differs"; exit 1; }
  say "void: pointer written and read back: $P void=$reason"
  st=$(state_of "$id")
  if [ "$st" = "PENDING" ]; then
    pair_cmd scancel "$id" >/dev/null 2>&1; rc=$?
    st2=$(state_of "$id")
    case "$st2" in ""|-|CANCELLED|COMPLETED|COMPLETING) say "void: scancel $id (rc=$rc), read back '${st2:--}' (gone)"; say "VOIDED key=$key job=$id cancelled=yes" ;;
      *) say "void: scancel $id (rc=$rc), read back '$st2': NOT cancelled"; say "VOIDED key=$key job=$id cancelled=no"; exit 1 ;; esac
  else say "void: relay $id is '${st:--}', not PENDING: not cancelled (a started relay reads the void pointer)"; say "VOIDED key=$key job=$id cancelled=no"; fi ;;
preflight-b)
  [ "$#" -eq 2 ] && is_id "$1" || refuse "usage: preflight-b <relay id> <lower limit>"
  id="$1"; lim="$2"; ls=$(pair_secs "$lim"); [ -n "$ls" ] || refuse "limit '$lim' is unreadable"
  in_tsv "" "$id" || refuse "relay $id is not in $TSV"
  REC="$LATE/log/preflight_b.$id.txt"
  st=$(state_of "$id"); [ "$st" = "PENDING" ] || refuse "relay $id is '${st:--}', not PENDING"
  before=$(pair_job_field "$id" TimeLimit); bs=$(pair_secs "$before")
  [ -n "$bs" ] && [ "$ls" -lt "$bs" ] || refuse "$lim is not below the relay's limit '$before'"
  pair_cmd scontrol update JobId="$id" TimeLimit="$lim" >/dev/null 2>&1; rc=$?
  after=$(pair_job_field "$id" TimeLimit)
  if [ "$(pair_secs "$after")" = "$ls" ]; then out=lowered; else out=not_lowered; fi
  say "PREFLIGHT_B job=$id before=$before asked=$lim after=$after outcome=$out rc=$rc"
  [ "$out" = "lowered" ] ;;
*) refuse "usage: bash slurm/relay_ctl.sh status | release <key> <id> | void <key> <id> <reason...> | preflight-b <id> <limit>" ;;
esac

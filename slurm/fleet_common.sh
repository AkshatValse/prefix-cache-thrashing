#!/usr/bin/env bash
# The FLEET job path (paper_icml/fleet_2026-12-03/SPEC.md Sec. 5): several single-GPU engines in one Slurm job, driven by ONE load
# generator through its --fleet flag. Sourced by slurm/fleet_job.sbatch AFTER its guard (and by slurm/delta_submit.sh for the plan),
# never run alone. It sources slurm/delta_common.sh unchanged (inventory, sampler, Part G, banner, closing line, flag check, canary,
# pool lines) and replaces only the engine lifecycle: delta_engine_down, delta_quick_kill and delta_planned_s are redefined below,
# and the driver is fleet_main (delta_main knows only its own modes).
#
# Modes (MODE):
#   fleet_smoke  the BRING-UP: the N engines at each candidate pool of FLEET_POOL_LIST in turn (start, pool line, spare memory per
#                card), then ONE short fleet run (FLEET_SMOKE_S, default 600 s) with FLEET_CONFIG (default the class-mixture,
#                sticky-router, low-rate config slurm/fleet_smoke_classes.yaml) at the first candidate that passed
#   fleet_run    the runs of a run list FLEET_RUNS (slurm/fleet_tool.py: run config seed arm planned_s [sets]), one generator per run
#                against all N engines, flush + canary of every engine between runs (FLEET_FRESH=1: a fresh start of all engines)
#   fleet_calib  old-path single-engine runs (E0a / Stage C per engine), FLEET_RUNS with an engine column; consecutive runs on
#                distinct engines run at once
# Every mode ends with the one closing line "DELTA_JOB_END mode=fleet_... ..." of delta_common.sh.
#
# Variables (all lists blank-separated, one word per engine or ONE word for all engines):
#   FLEET_N            local engines (default: the GPUs of the node; 0 when FLEET_ENDPOINTS is set and FLEET_N is not)
#   FLEET_NAMES        engine names, local engines first, then FLEET_ENDPOINTS (default e0..e{N-1})
#   FLEET_GPUS         one GPU index per local engine (default the first N of the node)
#   FLEET_PORT0        engine i listens on the next free port from FLEET_PORT0+i (default 20000 + job id % 20000)
#   FLEET_BIND_HOST    the engines' --host (127.0.0.1; 0.0.0.0 only for the UNPROVEN multi-node shape)
#   FLEET_ADVERTISE_HOST  the host the client and the health checks use for a local engine (127.0.0.1)
#   FLEET_ENDPOINTS    host:port of engines started elsewhere (another hetjob component): waited for, model-checked and flushed only.
#                      UNPROVEN.
#   FLEET_KV_TOKENS, FLEET_MEM_FRACTION   per local engine (default KV_TOKENS, MEM_FRACTION)
#   FLEET_WEIGHTS, FLEET_ALL_MISS_TOKENS, FLEET_LAMBDA_REF, FLEET_N_CAP, FLEET_HARDWARE   the fleet block's per-server values
#                      (numbers or path.json:key; FLEET_HARDWARE default: the node's hardware string)
#   FLEET_ROUTER (sticky_weighted), FLEET_REL_FACTOR (2.0), FLEET_ABS_GAP_S (30.0), FLEET_GATE (none), FLEET_AIMED_BURST (empty = null)
#   FLEET_CONFIG       the run config of fleet_smoke; FLEET_RUNS the run list of fleet_run / fleet_calib; FLEET_SET extra --set words
#   FLEET_POOL_LIST    fleet_smoke candidates "KV[:MEM_FRACTION] ..." (default "300000 250000 200000"), tried in this order
#   FLEET_POOL_TRY_ALL 1 (default): every candidate is started and recorded; 0: stop at the first that passes
#   FLEET_USABLE_MIB   the memory a card offers (default 40441 on gpuA100x4*, else the card's memory.total); FLEET_MIN_SPARE_MIB 512
#   FLEET_HEALTH_TIMEOUT_S (900) the start-up limit of ONE engine; STARTUP_ALLOW_S (600, delta_common.sh) what the plan books per start
#   FLEET_STOP_ALLOW_S (90), FLEET_CANARY_ALLOW_S (150), FLEET_GEN_ALLOW_S (240), FLEET_MARGIN_ALLOW_S (30)   plan allowances
#   FLEET_GEN_CMD      TESTS ONLY (refused unless DELTA_ENGINE=mock): the command that stands in for "python -m agentload"
#   RADIX              the engines' prefix cache as submitted: 0 off (--disable-radix-cache; the flag check needs it in the help text
#                      and every engine's log must report the cache disabled before any run), 1 or not given on; any other value is
#                      refused. MODE=fleet_calib: a run list whose "# job:" line names RADIX=<v> runs only with that value.
#   FLEET_CALIB_SALT   MODE=fleet_calib only: the workload.content_salt of EVERY run of the job (a whole number 0-999999999, no
#                      leading zero; 1 = the content salt of the earlier single-engine tests). Not given (the default): each run gets its index in the
#                      job (1, 2, 3, ...), as before. Given: written to fleet_settings.txt and job_events.log, and the generator's
#                      own run record holds the salt of each run (content_salt); any other MODE refuses the word.
#   (no variable)      MODE=fleet_smoke records the node's host memory (free -g, else /proc/meminfo) in host_memory.txt and the job
#                      log: before the engines start, after each candidate's engines are up, and after the smoke run (a host
#                      tier of the prefix cache, given through ENGINE_EXTRA_ARGS, takes host memory)
#   MOCK_KV, MOCK_SLOTS, MOCK_PER_UNCACHED_TOKEN_S   per-engine settings of the mock engine (tests)
#
# The MIXED fleet (slurm/fleet_hetjob.sbatch, modes fleet_het_smoke | fleet_het_run; UNPROVEN on the cluster): the job of component 0
# is this file's fleet_smoke / fleet_run with FLEET_ENDPOINTS = the engines of component 1 (slurm/fleet_remote_engines.sh) and:
#   FLEET_REMOTE_READY_FILE  the file component 1 writes once its engines are up (name, host:port, gpu, node, hardware per line);
#                      fleet_endpoints_ready waits for it, then checks from this node that every remote engine answers /health and
#                      /v1/models (fleet_reach_check, FLEET_REACH_TIMEOUT_S 60) and records the hardware string of every engine
#   FLEET_REMOTE_FAIL_FILE   the file component 1 writes when it fails (its reason ends this job at once); FLEET_REMOTE_WAIT_S (3600)
#   FLEET_HET_ALLOW_S  (300) what the plan books for the network probe, the reachability checks and the stop of component 1
# A job without FLEET_REMOTE_READY_FILE runs the old code path unchanged.
#
# Keep bash-3.2 compatible (indexed arrays only).

set -u -o pipefail

: "${FLEET_N:=}"; : "${FLEET_NAMES:=}"; : "${FLEET_GPUS:=}"; : "${FLEET_PORT0:=}"
: "${FLEET_BIND_HOST:=127.0.0.1}"; : "${FLEET_ADVERTISE_HOST:=127.0.0.1}"; : "${FLEET_ENDPOINTS:=}"
: "${FLEET_KV_TOKENS:=}"; : "${FLEET_MEM_FRACTION:=}"
: "${FLEET_WEIGHTS:=}"; : "${FLEET_ALL_MISS_TOKENS:=}"; : "${FLEET_LAMBDA_REF:=}"; : "${FLEET_N_CAP:=}"; : "${FLEET_HARDWARE:=}"
: "${FLEET_ROUTER:=sticky_weighted}"; : "${FLEET_REL_FACTOR:=2.0}"; : "${FLEET_ABS_GAP_S:=30.0}"; : "${FLEET_GATE:=none}"; : "${FLEET_AIMED_BURST:=}"
: "${FLEET_CONFIG:=slurm/fleet_smoke_classes.yaml}"; : "${FLEET_RUNS:=}"; : "${FLEET_SET:=}"; : "${FLEET_FRESH:=0}"
: "${FLEET_POOL_LIST:=300000 250000 200000}"; : "${FLEET_POOL_TRY_ALL:=1}"; : "${FLEET_SMOKE_S:=600}"; : "${FLEET_SMOKE_SEED:=0}"
: "${FLEET_USABLE_MIB:=}"; : "${FLEET_MIN_SPARE_MIB:=512}"
: "${FLEET_HEALTH_TIMEOUT_S:=900}"; : "${FLEET_STOP_ALLOW_S:=90}"; : "${FLEET_CANARY_ALLOW_S:=150}"; : "${FLEET_GEN_ALLOW_S:=240}"
: "${FLEET_MARGIN_ALLOW_S:=30}"; : "${FLEET_GEN_CMD:=}"
: "${FLEET_REMOTE_READY_FILE:=}"; : "${FLEET_REMOTE_FAIL_FILE:=}"; : "${FLEET_REMOTE_WAIT_S:=3600}"; : "${FLEET_REACH_TIMEOUT_S:=60}"
: "${FLEET_HET_ALLOW_S:=300}"
: "${FLEET_CALIB_SALT:=}"
: "${HICACHE_GB:=}"
FLEET_HW_FILE=""     # set only by the heterogeneous path (one hardware string per engine); empty: the old fleet block

# RADIX, the engines' prefix cache, AS SUBMITTED: 0 = off (every engine starts with --disable-radix-cache), 1 or unset = on; any other
# value is refused (fleet_radix_problem: by the job's own checks before any engine starts, slurm/fleet_remote_engines.sh and slurm/delta_submit.sh). It is kept here
# because the files sourced next set RADIX for the paths that are not the fleet's (slurm/engine_sglang.sh: 1 unless MODE=miss;
# slurm/engine_mock_tp.sh: 1), which overwrote a submitted RADIX=0 in job 24932996 (CHANGE_NOTE_2026-12-08.md of the FLEET package).
if [ -n "${RADIX+x}" ]; then FLEET_RADIX_SUBMITTED="$RADIX"; FLEET_RADIX_GIVEN=1; else FLEET_RADIX_SUBMITTED=""; FLEET_RADIX_GIVEN=0; fi

REPO_DIR="${REPO_DIR:-${DELTA_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}}"
source "$REPO_DIR/slurm/delta_common.sh"
source "$REPO_DIR/slurm/engine_${DELTA_ENGINE}_fleet.sh"
FLEET_TOOL="$REPO_DIR/slurm/fleet_tool.py"
# the submitted value back in force (the launchers, the canary's CACHE_EXPECTED of slurm/common.sh and fleet_settings.txt read RADIX);
# with RADIX=0 the flag check (check_engine_flags) requires --disable-radix-cache in the engine's help text
if [ "$FLEET_RADIX_GIVEN" = "1" ]; then RADIX="$FLEET_RADIX_SUBMITTED"; else RADIX=1; fi
ENGINE_NEEDS_NO_RADIX=0; [ "$RADIX" != "0" ] || ENGINE_NEEDS_NO_RADIX=1
export ENGINE_NEEDS_NO_RADIX
fleet_radix_problem() {   # prints why the job cannot run with the RADIX in force and returns 1; prints nothing and returns 0 when it can
  case "$RADIX" in
    0|1) ;;
    *) echo "RADIX must be 0 (prefix cache off: --disable-radix-cache) or 1 (on; the value when RADIX is not given), got '$RADIX'"; return 1 ;;
  esac
  # MODE=fleet_calib: a list whose "# job:" line names RADIX=<v> runs with that value only
  if [ "${MODE:-}" = "fleet_calib" ] && [ -n "${FLEET_RUNS:-}" ] && [ -f "$REPO_DIR/$FLEET_RUNS" ]; then
    local w
    w=$(grep -m1 '^# job:' "$REPO_DIR/$FLEET_RUNS" 2>/dev/null | tr -d '\r' | tr ' \t' '\n\n' | grep -m1 '^RADIX=' || true)
    if [ -n "$w" ] && [ "${w#RADIX=}" != "$RADIX" ]; then
      echo "the run list $FLEET_RUNS was written for ${w} (its '# job:' line); the RADIX in force is $RADIX$([ "$FLEET_RADIX_GIVEN" = "1" ] || echo ' (RADIX not given)')"
      return 1
    fi
  fi
  return 0
}
fleet_calib_salt_problem() {   # prints why FLEET_CALIB_SALT cannot be used and returns 1; prints nothing and returns 0 when it can
  [ -n "${FLEET_CALIB_SALT:-}" ] || return 0
  [ "${MODE:-}" = "fleet_calib" ] || { echo "FLEET_CALIB_SALT is a word of MODE=fleet_calib only (MODE=${MODE:-}); unset it"; return 1; }
  case "$FLEET_CALIB_SALT" in
    0|[1-9]|[1-9][0-9]|[1-9][0-9][0-9]|[1-9][0-9][0-9][0-9]|[1-9][0-9][0-9][0-9][0-9]|[1-9][0-9][0-9][0-9][0-9][0-9]|[1-9][0-9][0-9][0-9][0-9][0-9][0-9]|[1-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]|[1-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]) ;;
    *) echo "FLEET_CALIB_SALT must be a whole number 0-999999999 without a leading zero, got '$FLEET_CALIB_SALT'"; return 1 ;;
  esac
  return 0
}
fleet_kv_problem() {   # MODE=fleet_calib: a list whose "# job:" line names FLEET_KV_TOKENS=<v> runs with that value only (unset is another value);
                       # prints why and returns 1; prints nothing and returns 0 when it can run (every other MODE, a job line without the word)
  [ "${MODE:-}" = "fleet_calib" ] && [ -n "${FLEET_RUNS:-}" ] && [ -f "$REPO_DIR/$FLEET_RUNS" ] || return 0
  local w
  w=$(grep -m1 '^# job:' "$REPO_DIR/$FLEET_RUNS" 2>/dev/null | tr -d '\r' | tr ' \t' '\n\n' | grep -m1 '^FLEET_KV_TOKENS=' || true)
  [ -n "$w" ] || return 0
  if [ "${w#FLEET_KV_TOKENS=}" != "${FLEET_KV_TOKENS:-}" ]; then
    echo "the run list $FLEET_RUNS was written for ${w} (its '# job:' line); the FLEET_KV_TOKENS in force is $([ -n "${FLEET_KV_TOKENS:-}" ] && echo "${FLEET_KV_TOKENS}" || echo 'empty (FLEET_KV_TOKENS not given)')"
    return 1
  fi
  return 0
}
fleet_salt_line_problem() {   # MODE=fleet_calib: a list whose "# job:" line names FLEET_CALIB_SALT=<v> runs with that value only (unset is another value);
                              # prints why and returns 1; prints nothing and returns 0 when it can run (every other MODE, a job line without the word)
  [ "${MODE:-}" = "fleet_calib" ] && [ -n "${FLEET_RUNS:-}" ] && [ -f "$REPO_DIR/$FLEET_RUNS" ] || return 0
  local w
  w=$(grep -m1 '^# job:' "$REPO_DIR/$FLEET_RUNS" 2>/dev/null | tr -d '\r' | tr ' \t' '\n\n' | grep -m1 '^FLEET_CALIB_SALT=' || true)
  [ -n "$w" ] || return 0
  if [ "${w#FLEET_CALIB_SALT=}" != "${FLEET_CALIB_SALT:-}" ]; then
    echo "the run list $FLEET_RUNS was written for ${w} (its '# job:' line); the FLEET_CALIB_SALT in force is $([ -n "${FLEET_CALIB_SALT:-}" ] && echo "${FLEET_CALIB_SALT}" || echo 'empty (FLEET_CALIB_SALT not given)')"
    return 1
  fi
  return 0
}
fleet_calib_salt_of() {   # fleet_calib_salt_of RUN_INDEX: the content salt of a calibration run
  if [ -n "${FLEET_CALIB_SALT:-}" ]; then echo "$FLEET_CALIB_SALT"; else echo "$1"; fi
}
fleet_host_memory() {   # fleet_host_memory WHEN: the node's host memory into host_memory.txt and the job log (free -g, else /proc/meminfo)
  local f="$JOB_DIR/host_memory.txt" out
  if command -v free >/dev/null 2>&1; then out=$(free -g 2>&1); else out=$(grep -E '^(MemTotal|MemFree|MemAvailable|Cached|SwapTotal|SwapFree):' /proc/meminfo 2>&1 || echo "no free and no /proc/meminfo"); fi
  { echo "## $1 $(date +%T) ($(command -v free >/dev/null 2>&1 && echo 'free -g' || echo '/proc/meminfo, kB'))"; printf '%s\n' "$out"; } >> "$f"
  log "host memory ($1):"; printf '%s\n' "$out"
  return 0
}
fleet_radix_log_check() {   # RADIX=0 only, after an engine is healthy: its own log must report the radix cache disabled (the server
                            # arguments line: 'disable_radix_cache': True in SGLang 0.5.22's dictionary, or disable_radix_cache=True)
  local v; v=$(delta_server_arg_value "$SERVER_LOG" disable_radix_cache)
  FLEET_RADIX_LOGGED="${v:-NONE_FOUND}"
  [ "$v" = "True" ]
}
fleet_hicache_problem() {   # HICACHE_GB (positive whole GB, RADIX=1 only; checked against "# job:" HICACHE_GB= in MODE=fleet_calib)
  if [ -n "${HICACHE_GB:-}" ]; then
    case "$HICACHE_GB" in [1-9]|[1-9][0-9]|[1-9][0-9][0-9]) ;; *) echo "HICACHE_GB must be a positive whole number of GB (1..999), got '$HICACHE_GB'"; return 1 ;; esac
    [ "$RADIX" = "1" ] || { echo "HICACHE_GB=$HICACHE_GB requires RADIX=1 (hierarchical cache cannot run with RADIX=$RADIX)"; return 1; }
  fi
  if [ "${MODE:-}" = "fleet_calib" ] && [ -n "${FLEET_RUNS:-}" ] && [ -f "$REPO_DIR/$FLEET_RUNS" ]; then
    local w
    w=$(grep -m1 '^# job:' "$REPO_DIR/$FLEET_RUNS" 2>/dev/null | tr -d '\r' | tr ' \t' '\n\n' | grep -m1 '^HICACHE_GB=' || true)
    if [ -n "$w" ] && [ "${w#HICACHE_GB=}" != "${HICACHE_GB:-}" ]; then
      echo "the run list $FLEET_RUNS was written for ${w} (its '# job:' line); the HICACHE_GB in force is ${HICACHE_GB:-empty}"
      return 1
    fi
  fi
  return 0
}
fleet_hicache_log_check() {   # HICACHE_GB set only, after an engine is healthy: its log must report enable_hierarchical_cache=True
  local v s
  v=$(delta_server_arg_value "$SERVER_LOG" enable_hierarchical_cache)
  s=$(delta_server_arg_value "$SERVER_LOG" hicache_size)
  FLEET_HICACHE_LOGGED="enable_hierarchical_cache=${v:-NONE_FOUND},hicache_size=${s:-NONE_FOUND}"
  [ "$v" = "True" ] && [ "$s" = "$HICACHE_GB" ]
}
if [ -z "$FLEET_USABLE_MIB" ]; then case "$DELTA_PARTITION" in gpuA100x4*) FLEET_USABLE_MIB=40441 ;; esac; fi

# ================================================================================================ lists
fleet_word() {   # fleet_word LIST I: the I-th word (0-based), the only word of a one-word list, empty for an empty list
  local n i=0 w; n=$(echo "$1" | wc -w | tr -d ' ')
  [ "$n" -eq 0 ] && { echo ""; return 0; }
  [ "$n" -eq 1 ] && { echo "$1" | tr -d ' '; return 0; }
  for w in $1; do [ "$i" -eq "$2" ] && { echo "$w"; return 0; }; i=$((i + 1)); done
  echo ""
}
fleet_nwords() { echo "$1" | wc -w | tr -d ' '; }
fleet_list_ok() {   # fleet_list_ok NAME N: the variable holds 0, 1 or N words
  local v n; eval "v=\${$1:-}"; n=$(fleet_nwords "$v")
  [ "$n" -le 1 ] || [ "$n" -eq "$2" ] || die "$1 has $n words, want 1 or $2 (one per engine): '$v'"
}

# FL_NL local engines, FL_NALL all engines (local first, then FLEET_ENDPOINTS)
fleet_counts() {
  local ng; ng=$(echo "${DELTA_GPU_IDS:-}" | tr ',' '\n' | grep -c .)
  if [ -n "$FLEET_N" ]; then FL_NL="$FLEET_N"
  elif [ -n "$FLEET_ENDPOINTS" ]; then FL_NL=0
  else FL_NL="$ng"; fi
  case "$FL_NL" in ''|*[!0-9]*) die "FLEET_N must be an integer >= 0, got '$FL_NL'" ;; esac
  FL_NALL=$((FL_NL + $(fleet_nwords "$FLEET_ENDPOINTS")))
}

FL_NAME=(); FL_URL=(); FL_PORT=(); FL_GPU=(); FL_PID=(); FL_KV=(); FL_MF=(); FL_UP=()
fleet_setup() {   # names, GPUs, ports and URLs of every engine; refuses lists that do not fit
  fleet_counts
  local ng i w p last=0 ids
  ng=$(echo "$DELTA_GPU_IDS" | tr ',' '\n' | grep -c .)
  [ "$FL_NALL" -ge 1 ] || die "the fleet has no engine (FLEET_N=0 and no FLEET_ENDPOINTS)"
  [ "$FL_NL" -le "$ng" ] || die "FLEET_N=$FL_NL local engines need $FL_NL GPUs, the node has $ng (one GPU per engine)"
  if [ -n "$FLEET_NAMES" ]; then
    [ "$(fleet_nwords "$FLEET_NAMES")" -eq "$FL_NALL" ] || die "FLEET_NAMES has $(fleet_nwords "$FLEET_NAMES") names, the fleet has $FL_NALL engines"
  fi
  if [ -n "$FLEET_GPUS" ]; then
    [ "$(fleet_nwords "$FLEET_GPUS")" -eq "$FL_NL" ] || die "FLEET_GPUS has $(fleet_nwords "$FLEET_GPUS") words, want one per local engine ($FL_NL)"
    [ "$(echo "$FLEET_GPUS" | tr ' ' '\n' | grep . | sort | uniq -d | wc -l | tr -d ' ')" = "0" ] || die "FLEET_GPUS names a GPU twice: '$FLEET_GPUS'"
    for w in $FLEET_GPUS; do case ",$DELTA_GPU_IDS," in *",$w,"*) ;; *) die "FLEET_GPUS: GPU $w is not on this node ($DELTA_GPU_IDS)" ;; esac; done
  fi
  for v in FLEET_KV_TOKENS FLEET_MEM_FRACTION; do fleet_list_ok "$v" "$FL_NL"; done
  for v in FLEET_WEIGHTS FLEET_ALL_MISS_TOKENS FLEET_LAMBDA_REF FLEET_N_CAP FLEET_HARDWARE; do fleet_list_ok "$v" "$FL_NALL"; done
  [ -z "$FLEET_NAMES" ] || [ "$(echo "$FLEET_NAMES" | tr ' ' '\n' | grep . | sort | uniq -d | wc -l | tr -d ' ')" = "0" ] || die "FLEET_NAMES names an engine twice"
  p="${FLEET_PORT0:-$((20000 + ${SLURM_JOB_ID:-$$} % 20000))}"
  case "$p" in ''|*[!0-9]*) die "FLEET_PORT0 must be a port number, got '$p'" ;; esac
  ids=$(echo "$DELTA_GPU_IDS" | tr ',' ' ')
  i=0
  while [ "$i" -lt "$FL_NALL" ]; do
    FL_NAME[$i]=$(fleet_word "$FLEET_NAMES" "$i"); [ -n "$FLEET_NAMES" ] || FL_NAME[$i]="e$i"
    FL_PID[$i]=""; FL_UP[$i]=0
    if [ "$i" -lt "$FL_NL" ]; then
      if [ -n "$FLEET_GPUS" ]; then FL_GPU[$i]=$(fleet_word "$FLEET_GPUS" "$i"); [ "$FL_NL" -gt 1 ] || FL_GPU[$i]="$FLEET_GPUS"
      else FL_GPU[$i]=$(fleet_word "$ids" "$i"); fi
      w=$((p + i)); [ "$w" -gt "$last" ] || w=$((last + 1))
      local tries=0; while port_in_use "$w" && [ "$tries" -lt 50 ]; do w=$((w + 1)); tries=$((tries + 1)); done
      FL_PORT[$i]="$w"; last="$w"
      FL_URL[$i]="http://$FLEET_ADVERTISE_HOST:$w"
      FL_KV[$i]=$(fleet_word "${FLEET_KV_TOKENS:-$KV_TOKENS}" "$i"); FL_MF[$i]=$(fleet_word "${FLEET_MEM_FRACTION:-$MEM_FRACTION}" "$i")
    else
      w=$(fleet_word "$FLEET_ENDPOINTS" $((i - FL_NL))); [ "$(fleet_nwords "$FLEET_ENDPOINTS")" -gt 1 ] || w="$FLEET_ENDPOINTS"
      case "$w" in *:*[0-9]) ;; *) die "FLEET_ENDPOINTS word '$w' is not host:port" ;; esac
      FL_GPU[$i]="-"; FL_PORT[$i]="${w##*:}"; FL_URL[$i]="http://$w"; FL_KV[$i]="-"; FL_MF[$i]="-"
    fi
    i=$((i + 1))
  done
  { printf 'name\tlocal\tgpu\turl\tbind_host\tkv_tokens\tmem_fraction\n'
    i=0; while [ "$i" -lt "$FL_NALL" ]; do
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "${FL_NAME[$i]}" "$([ "$i" -lt "$FL_NL" ] && echo 1 || echo 0)" "${FL_GPU[$i]}" "${FL_URL[$i]}" \
        "$([ "$i" -lt "$FL_NL" ] && echo "$FLEET_BIND_HOST" || echo -)" "${FL_KV[$i]:-native}" "${FL_MF[$i]:-default}"; i=$((i + 1)); done
  } > "$JOB_DIR/fleet_engines.tsv"
  log "fleet: $FL_NALL engines ($FL_NL local): $(tr '\n' ';' < "$JOB_DIR/fleet_engines.tsv" | cut -c1-600)"
}
fleet_names() { local i=0 s=""; while [ "$i" -lt "$FL_NALL" ]; do s="$s ${FL_NAME[$i]}"; i=$((i + 1)); done; echo "${s# }"; }
fleet_urls() { local i=0 s=""; while [ "$i" -lt "$FL_NALL" ]; do s="$s ${FL_URL[$i]}"; i=$((i + 1)); done; echo "${s# }"; }
fleet_local_gpus() { local i=0 s=""; while [ "$i" -lt "$FL_NL" ]; do s="$s ${FL_GPU[$i]}"; i=$((i + 1)); done; echo "${s# }"; }

# ================================================================================================ engine lifecycle
fleet_wait_health() {   # fleet_wait_health URL LIMIT_S PID: 0 healthy, 1 the process died, 2 the limit passed (never exits the job)
  local url="$1" lim="$2" pid="${3:-}" t0; t0=$(date +%s)
  while :; do
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then return 1; fi
    if curl -sf -m "${HEALTH_CURL_MAX_S:-10}" -o /dev/null "$url"; then
      if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then return 1; fi
      return 0
    fi
    [ $(( $(date +%s) - t0 )) -lt "$lim" ] || return 2
    sleep "${HEALTH_POLL_S:-5}"
  done
}
fleet_model_ok() {   # fleet_model_ok URL: the engine lists SERVED_MODEL
  local body; body=$(curl -sf -m "${HEALTH_CURL_MAX_S:-10}" "$1/v1/models") || return 1
  case "$body" in *"\"$SERVED_MODEL\""*) return 0 ;; *) return 1 ;; esac
}
fleet_engine_up() {   # fleet_engine_up I DIR: start local engine I, its log and records in DIR; 0 up, 1 failed, 3 skipped for time
  local i="$1" dir="$2" lim t0 rc=0 res need
  mkdir -p "$dir"
  FLEET_ENGINE_IDX="$i"; TP=1; GPU_LIST="${FL_GPU[$i]}"; PORT="${FL_PORT[$i]}"; BASE_URL="${FL_URL[$i]}"
  KV_TOKENS="${FL_KV[$i]:-native}"; MEM_FRACTION="${FL_MF[$i]}"; STAGE_DIR="$dir"; SERVER_LOG="$dir/server.log"
  # the limit of this start: FLEET_HEALTH_TIMEOUT_S, cut to the wall time left (delta_health_limit, which also caps at HEALTH_TIMEOUT_S);
  # a start whose limit is below what the plan books for it (STARTUP_ALLOW_S) is not tried, as delta_engine_up does
  lim=$(delta_health_limit); [ "$lim" -le "$FLEET_HEALTH_TIMEOUT_S" ] || lim="$FLEET_HEALTH_TIMEOUT_S"
  need="$STARTUP_ALLOW_S"
  [ "$need" -le "$FLEET_HEALTH_TIMEOUT_S" ] || need="$FLEET_HEALTH_TIMEOUT_S"
  [ "$need" -le "$HEALTH_TIMEOUT_S" ] || need="$HEALTH_TIMEOUT_S"
  if [ "$lim" -lt "$need" ]; then
    echo "result=skipped_time limit=${lim}s engine=${FL_NAME[$i]} gpu=$GPU_LIST port=$PORT" > "$dir/startup.txt"
    echo "$(date +%T) engine ${FL_NAME[$i]} not started: start-up limit ${lim}s" >> "$JOB_DIR/job_events.log"
    return 3
  fi
  local why; why=$(fleet_radix_problem) || die "$why"   # (refused before any engine already; a start never runs with another value)
  echo "$(date +%T) launch engine ${FL_NAME[$i]} gpu=$GPU_LIST port=$PORT kv=$KV_TOKENS mem_fraction=${MEM_FRACTION:-default} radix=$RADIX" >> "$JOB_DIR/job_events.log"
  t0=$(date +%s)
  launch_engine
  FL_PID[$i]="$SERVER_PID"
  fleet_wait_health "$BASE_URL$HEALTH_PATH" "$lim" "$SERVER_PID" || rc=$?
  case "$rc" in 0) res=ok ;; 1) res=died ;; *) res=timeout ;; esac
  if [ "$rc" -eq 0 ] && ! fleet_model_ok "$BASE_URL"; then res=wrong_model; rc=1; fi
  if [ "$rc" -eq 0 ] && declare -F engine_post_health_check >/dev/null && ! engine_post_health_check; then res=post_health_failed; rc=1; fi
  if [ "$rc" -eq 0 ] && [ "$RADIX" = "0" ] && ! fleet_radix_log_check; then res=radix_cache_not_disabled; rc=1; fi
  if [ "$rc" -eq 0 ] && [ -n "${HICACHE_GB:-}" ] && [ "$DELTA_ENGINE" = "sglang" ] && ! fleet_hicache_log_check; then res=hicache_not_enabled; rc=1; fi
  echo "startup_s=$(( $(date +%s) - t0 )) result=$res engine=${FL_NAME[$i]} gpu=$GPU_LIST host=$FLEET_BIND_HOST port=$PORT kv_tokens=$KV_TOKENS mem_fraction=${MEM_FRACTION:-default} model=$MODEL limit=${lim}s radix=$RADIX${HICACHE_GB:+ hicache_gb=$HICACHE_GB}" > "$dir/startup.txt"
  if [ "$res" = "radix_cache_not_disabled" ]; then
    echo "$(date +%T) engine ${FL_NAME[$i]}: RADIX=0 but its log reports disable_radix_cache=$FLEET_RADIX_LOGGED" >> "$JOB_DIR/job_events.log"
    die "engine ${FL_NAME[$i]}: RADIX=0 but its log ($SERVER_LOG) does not report its radix cache as disabled (disable_radix_cache=$FLEET_RADIX_LOGGED); no run is started"
  fi
  if [ "$res" = "hicache_not_enabled" ]; then
    echo "$(date +%T) engine ${FL_NAME[$i]}: HICACHE_GB=$HICACHE_GB but its log reports $FLEET_HICACHE_LOGGED" >> "$JOB_DIR/job_events.log"
    die "engine ${FL_NAME[$i]}: HICACHE_GB=$HICACHE_GB but its log ($SERVER_LOG) does not report hierarchical cache enabled ($FLEET_HICACHE_LOGGED); no run is started"
  fi
  if [ "$rc" -ne 0 ]; then
    log "engine ${FL_NAME[$i]}: $res (limit ${lim}s); last lines of $SERVER_LOG:"; tail -n 20 "$SERVER_LOG" 2>/dev/null | cut -c1-300
    return 1
  fi
  log "engine ${FL_NAME[$i]} healthy on $BASE_URL after $(( $(date +%s) - t0 ))s"
  FL_UP[$i]=1
  delta_write_pool || true
  return 0
}
fleet_engines_up() {   # fleet_engines_up ROOT [first]: every local engine, ONE AT A TIME (shared compile caches); prints nothing;
                       # returns the failures. With "first" it stops at the first failure (the modes that stop anyway on a
                       # failure; the smoke's pool candidates try every engine)
  local i=0 bad=0 rc
  while [ "$i" -lt "$FL_NL" ]; do
    rc=0; fleet_engine_up "$i" "$1/${FL_NAME[$i]}" || rc=$?
    [ "$rc" -eq 0 ] || bad=$((bad + 1))
    i=$((i + 1))
    if [ "$bad" -gt 0 ] && [ "${2:-}" = "first" ] && [ "$i" -lt "$FL_NL" ]; then
      echo "$(date +%T) engine start stopped at the first failure: ${FL_NAME[$i]} and later not started" >> "$JOB_DIR/job_events.log"
      break
    fi
  done
  return "$bad"
}
fleet_reach_check() {   # fleet_reach_check FILE WHEN HOST:PORT...: from THIS node, curl /health and /v1/models of each endpoint until
                        # all answer or FLEET_REACH_TIMEOUT_S passes; one row per endpoint in FILE; prints the failed endpoints;
                        # returns their number. Used for the network probe and for the engines of the other component.
  local f="$1" when="$2" t0 ep left="" next code mcode body ok nfail=0 tries=0; shift 2
  [ -s "$f" ] || printf 'when\tfrom_host\tendpoint\thealth_http\tmodels_http\tmodel_listed\ttries\tseconds\tresult\n' > "$f"
  left="$*"; t0=$(date +%s)
  local -a res_ep=() res_row=()
  while :; do
    tries=$((tries + 1)); next=""
    for ep in $left; do
      code=$(curl -s -o /dev/null -m "${HEALTH_CURL_MAX_S:-10}" --connect-timeout 5 -w '%{http_code}' "http://$ep${HEALTH_PATH:-/health}" 2>/dev/null) || true
      body=$(curl -s -m "${HEALTH_CURL_MAX_S:-10}" --connect-timeout 5 -w '\n%{http_code}' "http://$ep/v1/models" 2>/dev/null) || true
      mcode=$(printf '%s\n' "$body" | tail -1); ok=no
      case "$body" in *"\"${SERVED_MODEL:-${MODEL:-}}\""*) ok=yes ;; esac
      if [ "$code" = "200" ] && [ "$mcode" = "200" ] && [ "$ok" = "yes" ]; then
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$when" "$(hostname 2>/dev/null)" "$ep" "$code" "$mcode" "$ok" "$tries" "$(( $(date +%s) - t0 ))" answered >> "$f"
      else
        next="$next $ep"; res_ep+=("$ep"); res_row+=("$(printf '%s\t%s\t%s\t%s' "${code:-000}" "${mcode:-000}" "$ok" "$tries")")
      fi
    done
    left="${next# }"
    [ -n "$left" ] || break
    [ $(( $(date +%s) - t0 )) -lt "$FLEET_REACH_TIMEOUT_S" ] || break
    sleep "${HEALTH_POLL_S:-5}"
  done
  local i
  for ep in $left; do
    nfail=$((nfail + 1)); i=${#res_ep[@]}
    while [ "$i" -gt 0 ]; do i=$((i - 1)); [ "${res_ep[$i]}" = "$ep" ] && break; done
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$when" "$(hostname 2>/dev/null)" "$ep" "${res_row[$i]}" "$(( $(date +%s) - t0 ))" NO_ANSWER >> "$f"
  done
  echo "$left"
  return "$nfail"
}
fleet_net_info() {   # fleet_net_info FILE: the addresses and names of this node (for a failed reachability check)
  { echo "## hostname: $(hostname 2>/dev/null) fqdn: $(hostname -f 2>/dev/null) date: $(date)"
    echo "## hostname -I: $(hostname -I 2>/dev/null)"; echo "## hostname -i: $(hostname -i 2>/dev/null)"
    echo "## SLURM: job=${SLURM_JOB_ID:-} nodelist=${SLURM_JOB_NODELIST:-} het0=${SLURM_JOB_NODELIST_HET_GROUP_0:-} het1=${SLURM_JOB_NODELIST_HET_GROUP_1:-}"
    echo "## ip addr"; ip addr 2>&1 || ifconfig -a 2>&1 || echo "(neither ip nor ifconfig)"
    echo "## ip route"; ip route 2>&1 || true
    echo "## listening sockets"; ss -ltn 2>&1 | head -40 || true
  } > "$1" 2>&1
}
fleet_endpoints_ready() {   # the engines of FLEET_ENDPOINTS (started elsewhere): health and model only. UNPROVEN.
  local i="$FL_NL" rc
  if [ -n "$FLEET_REMOTE_READY_FILE" ]; then fleet_het_endpoints_ready; return; fi
  while [ "$i" -lt "$FL_NALL" ]; do
    rc=0; fleet_wait_health "${FL_URL[$i]}$HEALTH_PATH" "$FLEET_HEALTH_TIMEOUT_S" "" || rc=$?
    [ "$rc" -eq 0 ] || die "the external engine ${FL_NAME[$i]} at ${FL_URL[$i]} is not healthy after ${FLEET_HEALTH_TIMEOUT_S}s"
    fleet_model_ok "${FL_URL[$i]}" || die "the external engine ${FL_NAME[$i]} at ${FL_URL[$i]} does not list '$SERVED_MODEL'"
    FL_UP[$i]=1; log "external engine ${FL_NAME[$i]} ready at ${FL_URL[$i]}"
    i=$((i + 1))
  done
}
fleet_het_endpoints_ready() {   # the heterogeneous job: wait for component 1's engines, check from here that each answers, record the
                                # hardware string of every engine (fleet_engines_hw.tsv, and the per-engine fleet block). UNPROVEN.
  local t0 i ep line failed n rc=0 hw0 want got
  t0=$(date +%s)
  log "waiting for the engines of component 1 ($FLEET_REMOTE_READY_FILE, at most ${FLEET_REMOTE_WAIT_S}s)"
  while [ ! -s "$FLEET_REMOTE_READY_FILE" ]; do
    if [ -n "$FLEET_REMOTE_FAIL_FILE" ] && [ -s "$FLEET_REMOTE_FAIL_FILE" ]; then
      die "component 1 failed before its engines were up: $(tr '\n' ' ' < "$FLEET_REMOTE_FAIL_FILE" | cut -c1-500)"
    fi
    [ $(( $(date +%s) - t0 )) -lt "$FLEET_REMOTE_WAIT_S" ] || die "the engines of component 1 are not up after ${FLEET_REMOTE_WAIT_S}s (no $FLEET_REMOTE_READY_FILE)"
    sleep "${HEALTH_POLL_S:-5}"
  done
  cp "$FLEET_REMOTE_READY_FILE" "$JOB_DIR/endpoints_component1.tsv"
  log "component 1 ready after $(( $(date +%s) - t0 ))s: $(cut -f1,2 "$FLEET_REMOTE_READY_FILE" | tr '\t\n' ': ' | cut -c1-400)"
  # the endpoints this job dials must be those component 1 started (a busy port there would have moved one)
  want=""; i="$FL_NL"; while [ "$i" -lt "$FL_NALL" ]; do want="$want ${FL_URL[$i]#http://}"; i=$((i + 1)); done
  got=$(awk -F'\t' 'NF >= 2 && $1 != "name" { printf " %s", $2 }' "$FLEET_REMOTE_READY_FILE")
  [ "$want" = "$got" ] || die "component 1 started its engines at${got:- nothing}, this job expected${want}"
  failed=$(fleet_reach_check "$JOB_DIR/net_check.tsv" engines $want) || rc=$?
  if [ "$rc" -ne 0 ]; then
    fleet_net_info "$JOB_DIR/netinfo_component0.txt"
    die "network: from $(hostname) the engine(s) of component 1 at ${failed} do not answer /health and /v1/models within ${FLEET_REACH_TIMEOUT_S}s (the probe on the same ports had answered; see $JOB_DIR/net_check.tsv, netinfo_component0.txt, and component 1's files)"
  fi
  # the hardware string of every engine: this node's for the local engines, component 1's line for each remote one
  hw0="$(hardware_string)"; FLEET_HW_FILE="$JOB_DIR/fleet_hardware.txt"; : > "$FLEET_HW_FILE"
  printf 'name\tcomponent\tnode\turl\tgpu\thardware\n' > "$JOB_DIR/fleet_engines_hw.tsv"
  i=0; while [ "$i" -lt "$FL_NL" ]; do
    echo "$hw0" >> "$FLEET_HW_FILE"
    printf '%s\t0\t%s\t%s\t%s\t%s\n' "${FL_NAME[$i]}" "$(hostname)" "${FL_URL[$i]}" "${FL_GPU[$i]}" "$hw0" >> "$JOB_DIR/fleet_engines_hw.tsv"
    i=$((i + 1))
  done
  n="$FL_NL"
  while IFS=$'\t' read -r line ep i want got <&4; do     # name endpoint gpu node hardware
    [ "$line" = "name" ] && continue
    [ -n "$ep" ] || continue
    echo "$got" >> "$FLEET_HW_FILE"
    printf '%s\t1\t%s\t%s\t%s\t%s\n' "${FL_NAME[$n]}" "$want" "http://$ep" "$i" "$got" >> "$JOB_DIR/fleet_engines_hw.tsv"
    FL_UP[$n]=1; n=$((n + 1))
  done 4< "$FLEET_REMOTE_READY_FILE"
  log "all $FL_NALL engines reachable from $(hostname); hardware per engine in $JOB_DIR/fleet_engines_hw.tsv"
  DELTA_DONE="$DELTA_DONE het_reach"
}
fleet_engines_down() {   # stop every local engine (and its children), then wait until no process holds a GPU
  local i=0 kids p
  while [ "$i" -lt "${FL_NL:-0}" ]; do
    if [ -n "${FL_PID[$i]:-}" ]; then
      kids=$(delta_pids_below "${FL_PID[$i]}")
      SERVER_PID="${FL_PID[$i]}"; stop_server
      for p in $kids; do kill "$p" 2>/dev/null || true; done
      FL_PID[$i]=""; FL_UP[$i]=0
    fi
    i=$((i + 1))
  done
  SERVER_PID=""
  delta_free_gpus
}
# the overrides delta_on_exit calls
delta_engine_down() { fleet_engines_down; }
FLEET_GEN_PIDS=""
delta_quick_kill() {
  echo "$(date +%T) quick kill: every engine, its children, the generators and the sampler" >> "${JOB_DIR:-/dev/null}/job_events.log" 2>/dev/null
  local i=0 p all=""
  while [ "$i" -lt "${FL_NL:-0}" ]; do [ -z "${FL_PID[$i]:-}" ] || all="$all $(delta_pids_below "${FL_PID[$i]}") ${FL_PID[$i]}"; i=$((i + 1)); done
  for p in $FLEET_GEN_PIDS; do all="$all $(delta_pids_below "$p") $p"; done
  for p in $all ${DELTA_SAMPLER_PID:-}; do kill -9 "$p" 2>/dev/null || true; done
}

# ================================================================================================ start state, memory margin
fleet_reset_all() {   # flush + canary on every engine; START_VERIFIED true only if every engine verified
  local i=0 all=true detail=""
  while [ "$i" -lt "$FL_NALL" ]; do
    BASE_URL="${FL_URL[$i]}"
    reset_and_verify
    [ "$START_VERIFIED" = "true" ] || all=false
    detail="$detail ${FL_NAME[$i]}:verified=$START_VERIFIED($START_DETAIL);"
    i=$((i + 1))
  done
  START_VERIFIED="$all"; START_DETAIL="fleet:${detail}"
  echo "$(date +%T) fleet reset: verified=$all" >> "$JOB_DIR/job_events.log"
}
fleet_margin() {   # fleet_margin WHEN: spare memory per card of the local engines (memory_margin.tsv); 0 all >= FLEET_MIN_SPARE_MIB
  local f="$JOB_DIR/memory_margin.tsv" q="$JOB_DIR/smi_memory_$1.csv" rc=0
  [ "$FL_NL" -gt 0 ] || return 0
  [ -s "$f" ] || printf 'when\tengine\tgpu\tname\ttotal_mib\tusable_mib\tused_mib\tspare_mib\tmargin_ok\n' > "$f"
  command -v nvidia-smi >/dev/null 2>&1 || { printf '%s\t-\t-\tnvidia-smi not found\t\t\t\t\tNO\n' "$1" >> "$f"; return 1; }
  # memory.free first (total - used overstates the spare by the driver's reserve); a tool without it: total/used only, and the
  # margin then needs FLEET_USABLE_MIB (fleet_tool.py margin refuses a row with neither)
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader,nounits > "$q" 2>"$q.err" \
    || nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader,nounits > "$q" 2>>"$q.err" \
    || { printf '%s\t-\t-\tquery failed\t\t\t\t\tNO\n' "$1" >> "$f"; return 1; }
  "$DELTA_TOOL_PY" "$FLEET_TOOL" margin --smi-csv "$q" --usable-mib "$FLEET_USABLE_MIB" --min-spare-mib "$FLEET_MIN_SPARE_MIB" \
      --gpus "$(fleet_local_gpus)" --names "$(fleet_names)" --when "$1" --out "$f" 2>>"$JOB_DIR/helper_margin.err" || rc=$?
  log "memory margin ($1): $(awk -F'\t' -v w="$1" '$1 == w { printf "%s gpu%s spare=%sMiB %s; ", $2, $3, $8, $9 }' "$f")"
  return "$rc"
}
fleet_peak() {   # the peak memory.used per GPU from the sampler, with the spare it leaves (memory_peak.tsv)
  [ -s "$JOB_DIR/gpu_state.csv" ] || return 0
  "$DELTA_TOOL_PY" "$FLEET_TOOL" peak --state-csv "$JOB_DIR/gpu_state.csv" > "$JOB_DIR/memory_peak_raw.tsv" 2>>"$JOB_DIR/helper_margin.err" || return 0
  awk -F'\t' -v u="$FLEET_USABLE_MIB" -v m="$FLEET_MIN_SPARE_MIB" 'BEGIN { print "gpu\tpeak_used_mib\tusable_mib\tspare_at_peak_mib\tmargin_ok" }
    { s = (u == "" ? "" : u - $2); print $1 "\t" $2 "\t" (u == "" ? "-" : u) "\t" (s == "" ? "-" : s) "\t" (s == "" ? "-" : (s >= m ? "yes" : "NO")) }' \
    "$JOB_DIR/memory_peak_raw.tsv" > "$JOB_DIR/memory_peak.tsv"
}

# ================================================================================================ the load generator
fleet_gen() {   # the load generator: python -m agentload (FLEET_GEN_CMD only in a mock test)
  if [ -n "$FLEET_GEN_CMD" ]; then $FLEET_GEN_CMD "$@"; else gen_python -m agentload "$@"; fi
}
fleet_write_block() {   # fleet_write_block FILE: the Sec. 1.3 block of this job's engines
  "$DELTA_TOOL_PY" "$FLEET_TOOL" fleet --names "$(fleet_names)" --urls "$(fleet_urls)" --weights "$FLEET_WEIGHTS" \
      --all-miss-tokens "$FLEET_ALL_MISS_TOKENS" --lambda-ref "$FLEET_LAMBDA_REF" --n-cap "$FLEET_N_CAP" --hardware "$FLEET_HARDWARE" \
      --hardware-default "$HW" --policy "$FLEET_ROUTER" --rel-factor "$FLEET_REL_FACTOR" --abs-gap-s "$FLEET_ABS_GAP_S" --gate "$FLEET_GATE" \
      --aimed-burst "$FLEET_AIMED_BURST" ${FLEET_HW_FILE:+--hardware-file "$FLEET_HW_FILE"} --out "$1"
}
fleet_record_run() {   # fleet_record_run RUN RC OUT_DIR START END VERIFIED NOTE
  [ -s "$JOB_DIR/fleet_runs.tsv" ] || printf 'run\trc\tout_dir\tstart\tend\tstart_verified\tnote\n' > "$JOB_DIR/fleet_runs.tsv"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$@" >> "$JOB_DIR/fleet_runs.tsv"
}
# fleet_run_one RUN CONFIG SEED ARM PLANNED_S SETS: one fleet run against every engine (the generator's --fleet)
fleet_run_one() {
  local run="$1" cfg="$2" seed="$3" arm="$4" planned="$5" sets="$6" d rc=0 t0 out dir yml w
  local -a extra=()
  dir="$JOB_DIR/runs/$run"; mkdir -p "$dir"; out="$dir/gen_stdout.txt"; yml="$JOB_DIR/fleet_$run.yaml"
  [ -f "$REPO_DIR/$cfg" ] || { log "run $run: config $cfg not found"; fleet_record_run "$run" 2 - - - "$START_VERIFIED" "config_missing"; FAILED_RUNS=$((FAILED_RUNS + 1)); return 2; }
  # the heterogeneous job: an engine of component 1 that died after it was up (FLEET_REMOTE_DEAD_FILE, written by
  # fleet_remote_engines.sh) means the run would be scored with one engine dead: refused and recorded, never run
  if [ -n "${FLEET_REMOTE_DEAD_FILE:-}" ] && [ -s "$FLEET_REMOTE_DEAD_FILE" ]; then
    log "run $run: not run: $(tr '\n' ' ' < "$FLEET_REMOTE_DEAD_FILE" | cut -c1-300)"
    fleet_record_run "$run" 2 - - - "$START_VERIFIED" "remote_engine_dead"; FAILED_RUNS=$((FAILED_RUNS + 1)); return 2
  fi
  d=$("$DELTA_TOOL_PY" "$FLEET_TOOL" duration --config "$REPO_DIR/$cfg" --sets "$FLEET_SET $sets" 2>"$dir/duration.err") || d=""
  if [ -z "$d" ] || awk -v d="$d" -v p="$planned" 'BEGIN { exit !(d + 0 > p + 0 || d + 0 <= 0) }'; then
    log "run $run: run.duration_s '${d:-unreadable}' is not within the planned ${planned}s of the list: not run"
    fleet_record_run "$run" 2 - - - "$START_VERIFIED" "duration_${d:-unreadable}_above_planned_$planned"; FAILED_RUNS=$((FAILED_RUNS + 1)); return 2
  fi
  fleet_write_block "$yml" || { fleet_record_run "$run" 2 - - - "$START_VERIFIED" "fleet_block_refused"; FAILED_RUNS=$((FAILED_RUNS + 1)); return 2; }
  cp "$yml" "$dir/fleet.yaml"
  [ "$arm" = "-" ] || extra+=(--set "meta.arm=$arm")
  set -f
  for w in $FLEET_SET $sets; do extra+=(--set "$w"); done
  for w in ${GEN_EXTRA:-}; do extra+=("$w"); done
  set +f
  RUN_IDX=$((RUN_IDX + 1))
  log "fleet run $run: $cfg seed=$seed arm=$arm salt=$RUN_IDX start_verified=$START_VERIFIED engines=$(fleet_names) extra=${extra[*]-}"
  t0=$(date +%T)
  fleet_gen run --config "$cfg" --fleet "$yml" --name "$run" --out-root "$RESULTS_ROOT" --seed "$seed" \
      --set "server.model=\"$SERVED_MODEL\"" \
      --set "server.request_token_ids=$REQUEST_TOKEN_IDS" \
      --set "workload.output_feedback=$OUTPUT_FEEDBACK" \
      --set "workload.content_salt=$RUN_IDX" \
      --set "meta.engine_label=\"$ENGINE_LABEL\"" \
      --set "meta.hardware=\"$HW\"" \
      --set "meta.start_state_verified=$START_VERIFIED" \
      --set "meta.start_state_detail=\"$START_DETAIL\"" ${extra[@]+"${extra[@]}"} > "$out" 2>&1 &
  FLEET_GEN_PIDS="$!"      # in the background, so that a SIGTERM reaches the job's trap at once (a foreground child defers it)
  wait "$FLEET_GEN_PIDS" || rc=$?
  FLEET_GEN_PIDS=""
  local od; od=$(grep '"out_dir"' "$out" | sed 's/.*"out_dir": "\(.*\)".*/\1/' | tail -1)
  [ -z "$od" ] || echo "$od" >> "$JOB_DIR/run_dirs_${RUN_TAG:-$MODE}.txt"
  fleet_record_run "$run" "$rc" "${od:--}" "$t0" "$(date +%T)" "$START_VERIFIED" "-"
  START_VERIFIED=false; START_DETAIL="no verified reset since the previous run"
  tail -n 5 "$out" | cut -c1-300
  if [ "$rc" -eq 0 ]; then DELTA_DONE="$DELTA_DONE run_$run"; else DELTA_FAILED="$DELTA_FAILED run_$run(rc=$rc)"; FAILED_RUNS=$((FAILED_RUNS + 1)); fi
  return "$rc"
}
fleet_need_fleet_flag() {   # the generator must offer --fleet (implementer ROUTER); checked before any engine starts
  local h; h=$(cd "$REPO_DIR" && fleet_gen run --help 2>&1) || true
  printf '%s\n' "$h" > "$JOB_DIR/generator_run_help.txt"
  help_has_flag "$h" --fleet || die "the load generator has no --fleet flag (python -m agentload run --help; saved in $JOB_DIR/generator_run_help.txt): this tree predates the fleet client"
}
fleet_runs_list() {   # the normalised run list (fleet_runs_list.tsv) or a refusal
  local m="$1"
  [ -n "$FLEET_RUNS" ] || die "MODE=$MODE needs FLEET_RUNS=<run list, relative to the repository top>"
  [ -f "$REPO_DIR/$FLEET_RUNS" ] || die "FLEET_RUNS file '$FLEET_RUNS' not found under $REPO_DIR"
  "$DELTA_TOOL_PY" "$FLEET_TOOL" runs --file "$REPO_DIR/$FLEET_RUNS" --mode "$m" --engines "$(fleet_names)" > "$JOB_DIR/fleet_runs_list.tsv" 2>"$JOB_DIR/fleet_runs_list.err" \
    || die "the run list $FLEET_RUNS is refused: $(head -c 400 "$JOB_DIR/fleet_runs_list.err")"
  cp "$REPO_DIR/$FLEET_RUNS" "$JOB_DIR/fleet_runs_input.tsv"
  echo "FLEET_RUNS=$FLEET_RUNS sha256=$(file_sha256 "$REPO_DIR/$FLEET_RUNS" 2>/dev/null || echo unavailable)" >> "$JOB_DIR/fleet_settings.txt"
}

# ================================================================================================ the modes
mode_fleet_smoke() {
  local cand kv mf tag bad rc chosen="" chosen_up="" ncand k=0 last pools i p ok
  ncand=$(fleet_nwords "$FLEET_POOL_LIST")
  mkdir -p "$JOB_DIR/bringup"
  printf 'candidate\tkv_tokens\tmem_fraction\tengine\tgpu\tresult\tstartup_s\tpool_tokens\tspare_mib_after_start\tmargin_ok\tcandidate_ok\n' > "$JOB_DIR/bringup/pools.tsv"
  # a second start at the chosen pool happens only when a later candidate was tried after it (as slurm/fleet_tool.py plan books it)
  local again=0; [ "$ncand" -gt 1 ] && [ "$FLEET_POOL_TRY_ALL" = "1" ] && again=$(( FL_NL * STARTUP_ALLOW_S ))
  local after=$(( FL_NL * FLEET_STOP_ALLOW_S + again + FL_NALL * FLEET_CANARY_ALLOW_S + FLEET_SMOKE_S + FLEET_GEN_ALLOW_S + GAP_S ))
  fleet_host_memory before_engines
  for cand in $FLEET_POOL_LIST; do
    k=$((k + 1)); kv="${cand%%:*}"; mf=""; case "$cand" in *:*) mf="${cand#*:}" ;; esac
    tag="kv$kv${mf:+_mf$mf}"
    if ! delta_time_left_for $(( FL_NL * STARTUP_ALLOW_S + FLEET_MARGIN_ALLOW_S + after )); then
      log "candidate $tag: not started (wall time)"; DELTA_FAILED="$DELTA_FAILED pool_${tag}_not_started_time"; continue
    fi
    i=0; while [ "$i" -lt "$FL_NL" ]; do FL_KV[$i]="$kv"; FL_MF[$i]="$mf"; i=$((i + 1)); done
    bad=0; fleet_engines_up "$JOB_DIR/bringup/$tag" || bad=$?
    sleep 5
    fleet_host_memory "after_start_$tag"
    rc=0; fleet_margin "after_start_$tag" || rc=$?
    ok=1; [ "$bad" -eq 0 ] && [ "$rc" -eq 0 ] || ok=0
    i=0; while [ "$i" -lt "$FL_NL" ]; do
      local d="$JOB_DIR/bringup/$tag/${FL_NAME[$i]}" res st pl sp mo
      res=$(sed -n 's/.*result=\([^ ]*\).*/\1/p' "$d/startup.txt" 2>/dev/null | head -1); st=$(sed -n 's/^startup_s=\([0-9]*\).*/\1/p' "$d/startup.txt" 2>/dev/null | head -1)
      pl=$(sed -n 's/^max_total_num_tokens=//p' "$d/pool.txt" 2>/dev/null | head -1)
      sp=$(awk -F'\t' -v w="after_start_$tag" -v e="${FL_NAME[$i]}" '$1 == w && $2 == e { print $8 }' "$JOB_DIR/memory_margin.tsv" 2>/dev/null | head -1)
      mo=$(awk -F'\t' -v w="after_start_$tag" -v e="${FL_NAME[$i]}" '$1 == w && $2 == e { print $9 }' "$JOB_DIR/memory_margin.tsv" 2>/dev/null | head -1)
      [ "$kv" = "native" ] || [ "$pl" = "$kv" ] || ok=0        # a pool the card cannot hold is sized down by the engine: not this candidate
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t' "$tag" "$kv" "${mf:-default}" "${FL_NAME[$i]}" "${FL_GPU[$i]}" "${res:-none}" "${st:--}" "${pl:-NONE}" "${sp:--}" "${mo:--}" >> "$JOB_DIR/bringup/pools.tsv"
      echo "" >> "$JOB_DIR/bringup/pools.tsv"
      i=$((i + 1))
    done
    # the last column of the candidate's rows: whether every engine started at exactly this pool with the margin kept
    awk -F'\t' -v OFS='\t' -v t="$tag" -v ok="$([ "$ok" = 1 ] && echo yes || echo no)" '$1 == t && $11 == "" { $11 = ok } { print }' "$JOB_DIR/bringup/pools.tsv" > "$JOB_DIR/bringup/pools.tmp" && mv "$JOB_DIR/bringup/pools.tmp" "$JOB_DIR/bringup/pools.tsv"
    log "candidate $tag: $([ "$ok" = 1 ] && echo PASSED || echo failed) ($bad engines not up, margin rc=$rc)"
    if [ "$ok" = 1 ]; then DELTA_DONE="$DELTA_DONE pool_$tag"; else DELTA_FAILED="$DELTA_FAILED pool_$tag"; fi
    if [ "$ok" = 1 ] && [ -z "$chosen" ]; then chosen="$cand"; fi
    if [ "$ok" = 1 ] && [ "$chosen" = "$cand" ] && { [ "$FLEET_POOL_TRY_ALL" != "1" ] || [ "$k" -eq "$ncand" ]; }; then
      chosen_up="$cand"; break
    fi
    fleet_engines_down || die "a GPU is still held after stopping the engines of candidate $tag"
  done
  echo "chosen=${chosen:-none}" > "$JOB_DIR/bringup/chosen.txt"
  [ -n "$chosen" ] || { log "no candidate pool passed: no fleet run"; DELTA_FAILED="$DELTA_FAILED smoke_not_run_no_pool"; return 0; }
  if [ "$chosen_up" != "$chosen" ]; then
    kv="${chosen%%:*}"; mf=""; case "$chosen" in *:*) mf="${chosen#*:}" ;; esac
    i=0; while [ "$i" -lt "$FL_NL" ]; do FL_KV[$i]="$kv"; FL_MF[$i]="$mf"; i=$((i + 1)); done
    bad=0; fleet_engines_up "$JOB_DIR/engines" first || bad=$?
    [ "$bad" -eq 0 ] || die "$bad engine(s) did not start again at the chosen pool $chosen"
    fleet_host_memory after_start_again
  fi
  fleet_endpoints_ready
  delta_step memory_margin_before_run fleet_margin before_run || true
  if ! delta_time_left_for $(( FL_NALL * FLEET_CANARY_ALLOW_S + FLEET_SMOKE_S + FLEET_GEN_ALLOW_S + GAP_S + FL_NL * FLEET_STOP_ALLOW_S )); then
    log "the smoke run does not fit the wall time left: not run"; DELTA_FAILED="$DELTA_FAILED smoke_not_run_time"; return 0
  fi
  fleet_reset_all
  fleet_run_one smoke "$FLEET_CONFIG" "$FLEET_SMOKE_SEED" - "$FLEET_SMOKE_S" "run.duration_s=$FLEET_SMOKE_S" || true
  delta_smoke_summary fleet "$JOB_DIR/runs/smoke/gen_stdout.txt" "$JOB_DIR/runs/smoke/smoke_summary.txt"
  delta_step memory_margin_after_run fleet_margin after_run || true
  fleet_host_memory after_run
  sleep "$GAP_S"
  fleet_engines_down || die "a GPU is still held after stopping the engines"
  fleet_peak
}

mode_fleet_run() {
  local run cfg seed arm planned eng sets n=0 i
  fleet_runs_list run
  local bad=0; fleet_engines_up "$JOB_DIR/engines" first || bad=$?
  [ "$bad" -eq 0 ] || die "$bad engine(s) did not start (see $JOB_DIR/engines/*/startup.txt)"
  fleet_endpoints_ready
  delta_step memory_margin_after_start fleet_margin after_start || true
  while IFS=$'\t' read -r run cfg seed arm planned eng sets <&3; do
    n=$((n + 1)); [ "$sets" = "-" ] && sets=""
    if ! delta_time_left_for $(( FL_NALL * FLEET_CANARY_ALLOW_S + planned + FLEET_GEN_ALLOW_S + GAP_S + FL_NL * FLEET_STOP_ALLOW_S )); then
      log "run $run: not started (wall time)"; fleet_record_run "$run" - - - - - "not_run_time"; DELTA_FAILED="$DELTA_FAILED run_${run}_not_run_time"; continue
    fi
    if [ "$FLEET_FRESH" = "1" ] && [ "$n" -gt 1 ]; then
      fleet_engines_down || die "a GPU is still held after stopping the engines before run $run"
      bad=0; fleet_engines_up "$JOB_DIR/engines_before_$run" first || bad=$?
      [ "$bad" -eq 0 ] || die "$bad engine(s) did not start again before run $run"
    fi
    fleet_reset_all
    fleet_run_one "$run" "$cfg" "$seed" "$arm" "$planned" "$sets" || true
    log "drain ${GAP_S}s after run $run"; sleep "$GAP_S"
  done 3< "$JOB_DIR/fleet_runs_list.tsv"
  delta_step memory_margin_end fleet_margin end || true
  fleet_engines_down || die "a GPU is still held after stopping the engines"
  fleet_peak
}

# fleet_calib: the old single-engine path, one generator per engine at once (server.base_url of that engine, no --fleet)
fleet_calib_one() {   # fleet_calib_one RUN CONFIG SEED ARM URL SALT SETS OUT: in the background
  local run="$1" cfg="$2" seed="$3" arm="$4" url="$5" salt="$6" sets="$7" out="$8" w
  local -a extra=()
  [ "$arm" = "-" ] || extra+=(--set "meta.arm=$arm")
  set -f; for w in $FLEET_SET $sets; do extra+=(--set "$w"); done; for w in ${GEN_EXTRA:-}; do extra+=("$w"); done; set +f
  fleet_gen run --config "$cfg" --name "$run" --out-root "$RESULTS_ROOT" --seed "$seed" \
      --set "server.base_url=\"$url\"" --set "server.model=\"$SERVED_MODEL\"" --set "server.request_token_ids=$REQUEST_TOKEN_IDS" \
      --set "workload.output_feedback=$OUTPUT_FEEDBACK" --set "workload.content_salt=$salt" --set "meta.engine_label=\"$ENGINE_LABEL\"" \
      --set "meta.hardware=\"$HW\"" --set "meta.start_state_verified=$START_VERIFIED" --set "meta.start_state_detail=\"$START_DETAIL\"" \
      ${extra[@]+"${extra[@]}"} > "$out" 2>&1
}
mode_fleet_calib() {
  fleet_runs_list calib
  fleet_host_memory before_engines
  local bad=0; fleet_engines_up "$JOB_DIR/engines" first || bad=$?
  [ "$bad" -eq 0 ] || die "$bad engine(s) did not start (see $JOB_DIR/engines/*/startup.txt)"
  fleet_host_memory after_start
  fleet_endpoints_ready
  delta_step memory_margin_after_start fleet_margin after_start || true
  local wave="" wave_eng="" wmax=0 line
  # waves: consecutive runs on distinct engines
  fleet_calib_wave() {
    [ -n "$wave" ] || return 0
    if ! delta_time_left_for $(( FL_NALL * FLEET_CANARY_ALLOW_S + wmax + FLEET_GEN_ALLOW_S + GAP_S + FL_NL * FLEET_STOP_ALLOW_S )); then
      log "wave [$wave_eng]: not started (wall time)"; DELTA_FAILED="$DELTA_FAILED calib_wave_not_run_time"; wave=""; wave_eng=""; wmax=0; return 0
    fi
    fleet_reset_all
    local pids="" r c s a p e st rc j=0 u od t0; t0=$(date +%T)
    while IFS=$'\t' read -r r c s a p e st; do
      [ -n "$r" ] || continue
      [ "$st" = "-" ] && st=""
      u=""; j=0; while [ "$j" -lt "$FL_NALL" ]; do [ "${FL_NAME[$j]}" = "$e" ] && u="${FL_URL[$j]}"; j=$((j + 1)); done
      mkdir -p "$JOB_DIR/runs/$r"
      # the run's own run.duration_s must be within the planned seconds of the list (as in fleet_run_one): the wave's wall-time
      # check uses the planned figure
      local d; d=$("$DELTA_TOOL_PY" "$FLEET_TOOL" duration --config "$REPO_DIR/$c" --sets "$FLEET_SET $st" 2>"$JOB_DIR/runs/$r/duration.err") || d=""
      if [ -z "$d" ] || awk -v d="$d" -v p="$p" 'BEGIN { exit !(d + 0 > p + 0 || d + 0 <= 0) }'; then
        log "calib run $r: run.duration_s '${d:-unreadable}' is not within the planned ${p}s of the list: not run"
        fleet_record_run "$r" 2 - - - "$START_VERIFIED" "duration_${d:-unreadable}_above_planned_$p"
        DELTA_FAILED="$DELTA_FAILED run_$r(duration)"; FAILED_RUNS=$((FAILED_RUNS + 1)); continue
      fi
      RUN_IDX=$((RUN_IDX + 1))
      local salt; salt=$(fleet_calib_salt_of "$RUN_IDX")
      if [ -n "$FLEET_CALIB_SALT" ]; then
        log "calib run $r on $e ($u): $c seed=$s salt=$salt (FLEET_CALIB_SALT)"
        echo "$(date +%T) calib run $r: content_salt=$salt (FLEET_CALIB_SALT)" >> "$JOB_DIR/job_events.log"
      else
        log "calib run $r on $e ($u): $c seed=$s salt=$RUN_IDX"
      fi
      fleet_calib_one "$r" "$c" "$s" "$a" "$u" "$salt" "$st" "$JOB_DIR/runs/$r/gen_stdout.txt" &
      pids="$pids $!:$r"; FLEET_GEN_PIDS="$FLEET_GEN_PIDS $!"
    done <<< "$(printf '%b' "$wave")"
    for p in $pids; do
      rc=0; wait "${p%%:*}" || rc=$?; r="${p#*:}"
      od=$(grep '"out_dir"' "$JOB_DIR/runs/$r/gen_stdout.txt" | sed 's/.*"out_dir": "\(.*\)".*/\1/' | tail -1)
      [ -z "$od" ] || echo "$od" >> "$JOB_DIR/run_dirs_${RUN_TAG:-$MODE}.txt"
      fleet_record_run "$r" "$rc" "${od:--}" "$t0" "$(date +%T)" "$START_VERIFIED" "-"
      if [ "$rc" -eq 0 ]; then DELTA_DONE="$DELTA_DONE run_$r"; else DELTA_FAILED="$DELTA_FAILED run_$r(rc=$rc)"; FAILED_RUNS=$((FAILED_RUNS + 1)); fi
    done
    FLEET_GEN_PIDS=""; START_VERIFIED=false; START_DETAIL="no verified reset since the previous run"
    log "drain ${GAP_S}s after the wave [$wave_eng]"; sleep "$GAP_S"
    wave=""; wave_eng=""; wmax=0
  }
  local run cfg seed arm planned eng sets
  while IFS=$'\t' read -r run cfg seed arm planned eng sets <&3; do
    case " $wave_eng " in *" $eng "*) fleet_calib_wave ;; esac
    wave="$wave$run\t$cfg\t$seed\t$arm\t$planned\t$eng\t$sets\n"; wave_eng="$wave_eng $eng"
    [ "$planned" -le "$wmax" ] || wmax="$planned"
  done 3< "$JOB_DIR/fleet_runs_list.tsv"
  fleet_calib_wave
  delta_step memory_margin_end fleet_margin end || true
  fleet_host_memory end
  fleet_engines_down || die "a GPU is still held after stopping the engines"
  fleet_peak
}

# ================================================================================================ plan, validation, driver
fleet_planned_s() {   # the job's own arithmetic (slurm/fleet_tool.py plan); delta_time_budget and slurm/delta_submit.sh call it
  local m b fresh=0 names="" i=0 het=0 np p
  fleet_counts
  b=$(delta_burn_planned_s)
  case "$MODE" in fleet_smoke) m=smoke ;; fleet_run) m=run ;; fleet_calib) m=calib ;; fleet_het_smoke) m=smoke; het=1 ;; fleet_het_run) m=run; het=1 ;; *) return 1 ;; esac
  [ "$FLEET_FRESH" = "1" ] && fresh=1
  if [ -n "$FLEET_NAMES" ]; then names="$FLEET_NAMES"; else while [ "$i" -lt "$FL_NALL" ]; do names="$names e$i"; i=$((i + 1)); done; fi
  if [ "$m" != "smoke" ]; then
    [ -n "$FLEET_RUNS" ] || { echo "MODE=$MODE needs FLEET_RUNS" >&2; return 1; }
  fi
  np=$(fleet_nwords "$FLEET_POOL_LIST")
  if [ "$het" = "0" ]; then
    "$DELTA_TOOL_PY" "$FLEET_TOOL" plan --mode "$m" ${FLEET_RUNS:+--file "$REPO_DIR/$FLEET_RUNS"} --engines "$names" --n-local "$FL_NL" --n-all "$FL_NALL" \
        --n-pools "$np" --startup-allow-s "$STARTUP_ALLOW_S" --stop-allow-s "$FLEET_STOP_ALLOW_S" \
        --canary-allow-s "$FLEET_CANARY_ALLOW_S" --gen-allow-s "$FLEET_GEN_ALLOW_S" --gap-s "$GAP_S" --burn-s "$b" \
        --margin-allow-s "$FLEET_MARGIN_ALLOW_S" --smoke-s "$FLEET_SMOKE_S" --fresh "$fresh" --try-all "$FLEET_POOL_TRY_ALL"
    return
  fi
  # the heterogeneous job: the plan of component 0 (its local engines, the canary and the runs over ALL engines) with as many pool
  # candidates as the longer of the two lists (component 1 starts its own at the same time), plus FLEET_HET_ALLOW_S
  [ "$(fleet_nwords "${FLEET_POOL_LIST_1:-}")" -le "$np" ] || np=$(fleet_nwords "${FLEET_POOL_LIST_1:-}")
  p=$("$DELTA_TOOL_PY" "$FLEET_TOOL" plan --mode "$m" ${FLEET_RUNS:+--file "$REPO_DIR/$FLEET_RUNS"} --engines "$names" --n-local "$FL_NL" --n-all "$FL_NALL" \
      --n-pools "$np" --startup-allow-s "$STARTUP_ALLOW_S" --stop-allow-s "$FLEET_STOP_ALLOW_S" \
      --canary-allow-s "$FLEET_CANARY_ALLOW_S" --gen-allow-s "$FLEET_GEN_ALLOW_S" --gap-s "$GAP_S" --burn-s "$b" \
      --margin-allow-s "$FLEET_MARGIN_ALLOW_S" --smoke-s "$FLEET_SMOKE_S" --fresh "$fresh" --try-all "$FLEET_POOL_TRY_ALL") || return 1
  case "$p" in ''|*[!0-9]*) return 1 ;; esac
  echo $((p + FLEET_HET_ALLOW_S))
}
delta_planned_s() { fleet_planned_s; }

fleet_validate() {
  case "$MODE" in
    fleet_smoke|fleet_run|fleet_calib) ;;
    fleet_het_smoke|fleet_het_run) [ -n "$FLEET_REMOTE_READY_FILE" ] || die "MODE=$MODE runs only inside slurm/fleet_hetjob.sbatch (no FLEET_REMOTE_READY_FILE)" ;;
    *) die "MODE must be fleet_smoke|fleet_run|fleet_calib, got '$MODE'" ;;
  esac
  case "$OUTPUT_FEEDBACK" in server|synthetic) ;; *) die "OUTPUT_FEEDBACK must be server|synthetic, got '$OUTPUT_FEEDBACK'" ;; esac
  if [ -n "$FLEET_GEN_CMD" ] && [ "$DELTA_ENGINE" != "mock" ]; then die "FLEET_GEN_CMD is for tests with the mock engine only"; fi
  case "$FLEET_POOL_TRY_ALL" in 0|1) ;; *) die "FLEET_POOL_TRY_ALL must be 0 or 1" ;; esac
  case "$FLEET_FRESH" in 0|1) ;; *) die "FLEET_FRESH must be 0 or 1" ;; esac
  local c; for c in $FLEET_POOL_LIST; do case "${c%%:*}" in native|[1-9]*) ;; *) die "FLEET_POOL_LIST entry '$c' is not KV[:MEM_FRACTION]" ;; esac; done
  case "$MODE" in fleet_smoke|fleet_het_smoke)
    [ -n "$FLEET_POOL_LIST" ] || die "FLEET_POOL_LIST is empty"
    [ -f "$REPO_DIR/$FLEET_CONFIG" ] || die "FLEET_CONFIG '$FLEET_CONFIG' not found" ;;
  esac
  local why; why=$(fleet_radix_problem) || die "$why"
  why=$(fleet_calib_salt_problem) || die "$why"
  why=$(fleet_kv_problem) || die "$why"
  why=$(fleet_salt_line_problem) || die "$why"
  why=$(fleet_hicache_problem) || die "$why"
  local v; for v in $(engine_required_vars); do require_set "$v"; done
  fleet_setup
  case "$MODE" in fleet_smoke|fleet_run|fleet_het_smoke|fleet_het_run) fleet_need_fleet_flag ;; esac
  { echo "MODE=$MODE DELTA_ENGINE=$DELTA_ENGINE MODEL=$MODEL HF_REVISION=${HF_REVISION:-} CONTEXT_LEN=$CONTEXT_LEN POLICY=$POLICY REFRESH=$REFRESH"
    echo "RADIX=$RADIX"
    echo "RADIX_SUBMITTED=$([ "$FLEET_RADIX_GIVEN" = "1" ] && echo "$FLEET_RADIX_SUBMITTED" || echo '<not given>') ENGINE_NEEDS_NO_RADIX=$ENGINE_NEEDS_NO_RADIX"
    for v in FLEET_N FLEET_NAMES FLEET_GPUS FLEET_PORT0 FLEET_BIND_HOST FLEET_ADVERTISE_HOST FLEET_ENDPOINTS FLEET_KV_TOKENS FLEET_MEM_FRACTION \
             FLEET_WEIGHTS FLEET_ALL_MISS_TOKENS FLEET_LAMBDA_REF FLEET_N_CAP FLEET_HARDWARE FLEET_ROUTER FLEET_REL_FACTOR FLEET_ABS_GAP_S \
             FLEET_GATE FLEET_AIMED_BURST FLEET_CONFIG FLEET_RUNS FLEET_SET FLEET_FRESH FLEET_POOL_LIST FLEET_POOL_TRY_ALL FLEET_SMOKE_S \
             FLEET_USABLE_MIB FLEET_MIN_SPARE_MIB FLEET_HEALTH_TIMEOUT_S STARTUP_ALLOW_S GAP_S FLEET_GEN_CMD; do eval "echo \"$v=\${$v}\""; done
    # given only: a job without the word writes the same file as before
    [ -z "$FLEET_CALIB_SALT" ] || echo "FLEET_CALIB_SALT=$FLEET_CALIB_SALT (workload.content_salt of every run of this job)"
    [ -z "${HICACHE_GB:-}" ] || echo "HICACHE_GB=$HICACHE_GB (--enable-hierarchical-cache --hicache-size $HICACHE_GB)"
  } >> "$JOB_DIR/fleet_settings.txt"
}

fleet_main() {
  cd "$REPO_DIR" || die "cannot cd to $REPO_DIR"
  if [ -n "$DELTA_MODULES" ] && command -v module >/dev/null 2>&1; then module load $DELTA_MODULES || die "module load $DELTA_MODULES failed"; fi
  DELTA_INCLUDE_ENV_BEFORE="CPATH=${CPATH:-<unset>} C_INCLUDE_PATH=${C_INCLUDE_PATH:-<unset>} CPLUS_INCLUDE_PATH=${CPLUS_INCLUDE_PATH:-<unset>}"
  unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH
  delta_plain_compiler_env
  require_set ENV_GEN
  [ "${FLUSH_PATH:-/flush_cache}" = "/flush_cache" ] || die "FLUSH_PATH is ${FLUSH_PATH:-}, the default is /flush_cache"
  : "${REQUEST_TOKEN_IDS:=$([ "$OUTPUT_FEEDBACK" = "server" ] && echo true || echo false)}"
  export REQUEST_TOKEN_IDS
  ENGINE_LABEL="delta-$MODE"
  TS=$(date +%Y%m%d-%H%M%S)
  JOB_DIR="$RESULTS_ROOT/delta_job_logs/${SLURM_JOB_ID:-local}-$TS"
  mkdir -p "$JOB_DIR" "$REPO_DIR/logs" 2>/dev/null || mkdir -p "$JOB_DIR"
  STAGE_DIR="$JOB_DIR"; SERVER_LOG="$JOB_DIR/server.log"
  : "${SERVED_MODEL:=$MODEL}"
  DELTA_GPU_IDS=""; FL_NL=0; FL_NALL=0
  exec 6>&1 7>&2
  trap 'delta_on_exit' EXIT
  trap 'exit 143' TERM INT
  local py
  for py in "$DELTA_TOOL_PY" "$DELTA_BURN_PY"; do
    [ -x "$py" ] || die "the helper python '$py' is not an executable file (DELTA_ENV_GEN=$DELTA_ENV_GEN, DELTA_ENV_ENGINE=$DELTA_ENV_ENGINE)"
  done
  if [ "$DELTA_ENGINE" = "sglang" ]; then delta_check_shim || die "the CUDA shim '$DELTA_CUDA_SHIM' is missing or incomplete (see $JOB_DIR/shim_check.txt)"; fi
  local inv_rc=0
  delta_inventory || inv_rc=$?
  HW="$(hardware_string)"; export AGENTLOAD_HARDWARE="$HW"
  delta_banner 2>&1 | tee "$JOB_DIR/banner.txt"
  [ "$inv_rc" -eq 0 ] || die "hardware check failed: $(tr '\n' ' ' < "$JOB_DIR/hardware_check.txt" 2>/dev/null | cut -c1-400)"
  fleet_validate
  [ "$DELTA_ENGINE" = "mock" ] || record_environment
  delta_time_budget
  [ "$FL_NL" -eq 0 ] || check_flags_or_die
  delta_step sampler delta_sampler_start || true
  DELTA_END_PENDING=1
  delta_step partG_start delta_burn start || true
  case "$MODE" in
    fleet_smoke|fleet_het_smoke) mode_fleet_smoke ;;
    fleet_run|fleet_het_run) mode_fleet_run ;;
    fleet_calib) mode_fleet_calib ;;
  esac
  delta_end_burn
  log "mode $MODE finished (failed steps: ${DELTA_FAILED:-none}); job dir $JOB_DIR"
  [ -z "$DELTA_FAILED" ] && [ "$FAILED_RUNS" -eq 0 ]
}

#!/usr/bin/env bash
# Component 1 of slurm/fleet_hetjob.sbatch (started there with srun --het-group=1): the engines of the second node of the MIXED fleet.
# UNPROVEN ON THE CLUSTER: tested on a PC only, with two process groups on localhost (tests/test_fleet_het.py).
#
# In this order:
#   1. this node's names and addresses -> $FLEET_SHARE/netinfo_1.txt; the GPU inventory and hardware string (delta_inventory)
#   2. the engine ports (fleet_setup); a NETWORK PROBE (slurm/fleet_tool.py probe-serve) listens on every one of them, bound to
#      FLEET_BIND_HOST_1 (default 0.0.0.0, never 127.0.0.1 on the cluster), and answers /health and /v1/models; it checks itself on
#      this node (probe_self_1.tsv) and publishes "endpoints <host:port ...>" in FLEET_PROBE_FILE, under the address the other node
#      dials: FLEET_ADVERTISE_HOST_1, else the first non-loopback IPv4 address of this node (hostname -I, hostname -i, ip addr)
#   3. waits for FLEET_GO_FILE (component 0 reached every probe port) or FLEET_STOP_FILE (it did not: no engine is started)
#   4. stops the probe, starts the engines one at a time (fleet_engines_up of slurm/fleet_common.sh), each on its own GPU; for
#      MODE=fleet_het_smoke at each candidate of FLEET_POOL_LIST_1 (default FLEET_POOL_LIST) until one passes on every engine
#      (pool line = candidate, memory.free margin per card), for MODE=fleet_het_run at FLEET_KV_TOKENS_1 / FLEET_MEM_FRACTION_1
#   5. writes FLEET_EP_FILE (name, host:port, gpu, node, hardware per engine), then waits for FLEET_STOP_FILE
#   6. on EVERY exit (stop file, failure, SIGTERM from srun or the time limit) stops its engines and the probe; a failure before the
#      engines were up writes FLEET_FAIL_FILE with the reason (component 0 ends at once and says why); FLEET_STOPPED_FILE at the end
# Settings of this component: FLEET_N_1, FLEET_NAMES_1, FLEET_GPUS_1, FLEET_KV_TOKENS_1, FLEET_MEM_FRACTION_1, FLEET_PORT0_1,
# FLEET_POOL_LIST_1, FLEET_USABLE_MIB_1, FLEET_BIND_HOST_1, FLEET_ADVERTISE_HOST_1; the engine-wide ones (MODEL, CONTEXT_LEN, ...) are
# the job's. Its files go to $FLEET_SHARE/component1_<host>/.
set -u -o pipefail
: "${FLEET_SHARE:?}"; : "${FLEET_PROBE_FILE:?}"; : "${FLEET_GO_FILE:?}"; : "${FLEET_STOP_FILE:?}"; : "${FLEET_EP_FILE:?}"
: "${FLEET_FAIL_FILE:?}"; : "${FLEET_STOPPED_FILE:?}"; : "${DELTA_PARTITION_1:?}"
: "${FLEET_PROBE_WAIT_S:=900}"; : "${FLEET_REMOTE_POLL_S:=5}"
FAIL_EARLY() { echo "component 1 on $(hostname 2>/dev/null): $*" > "$FLEET_FAIL_FILE.tmp"; mv "$FLEET_FAIL_FILE.tmp" "$FLEET_FAIL_FILE"; echo "FATAL: $*" >&2; exit 1; }
POOL0="${FLEET_POOL_LIST:-300000 250000 200000}"
export DELTA_PARTITION="$DELTA_PARTITION_1"
export FLEET_N="${FLEET_N_1:-}" FLEET_NAMES="${FLEET_NAMES_1:-}" FLEET_GPUS="${FLEET_GPUS_1:-}" FLEET_KV_TOKENS="${FLEET_KV_TOKENS_1:-}"
export FLEET_MEM_FRACTION="${FLEET_MEM_FRACTION_1:-}" FLEET_PORT0="${FLEET_PORT0_1:-}" FLEET_USABLE_MIB="${FLEET_USABLE_MIB_1:-}"
export FLEET_POOL_LIST="${FLEET_POOL_LIST_1:-$POOL0}" FLEET_ENDPOINTS="" FLEET_REMOTE_READY_FILE="" FLEET_HARDWARE=""
export FLEET_BIND_HOST="${FLEET_BIND_HOST_1:-0.0.0.0}"
# this node checks its own engines on the bind address (127.0.0.1 for 0.0.0.0); the other node dials the published address
if [ "$FLEET_BIND_HOST" = "0.0.0.0" ]; then FLEET_ADVERTISE_HOST=127.0.0.1; else FLEET_ADVERTISE_HOST="$FLEET_BIND_HOST"; fi
export FLEET_ADVERTISE_HOST
node_address() {   # the first IPv4 address of this node that is not a loopback one
  local a
  for a in $(hostname -I 2>/dev/null) $(hostname -i 2>/dev/null) \
           $(ip -4 -o addr show scope global 2>/dev/null | awk '{ sub(/\/.*/, "", $4); print $4 }'); do
    case "$a" in 127.*|*:*|'') ;; [0-9]*.[0-9]*.[0-9]*.[0-9]*) echo "$a"; return 0 ;; esac
  done
  return 1
}
PUBLISH_HOST="${FLEET_ADVERTISE_HOST_1:-$(node_address || true)}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"; export REPO_DIR
[ -n "$PUBLISH_HOST" ] || FAIL_EARLY "no address of this node that the other node could dial (hostname -I, hostname -i, ip addr gave only loopback or nothing); set FLEET_ADVERTISE_HOST_1"
case "$PUBLISH_HOST" in
  127.*|localhost) [ "${DELTA_ENGINE:-}" = "mock" ] || FAIL_EARLY "the published address '$PUBLISH_HOST' is a loopback address: the other node cannot reach it" ;;
esac
case "$FLEET_BIND_HOST" in
  127.0.0.1|localhost) [ "${DELTA_ENGINE:-}" = "mock" ] || FAIL_EARLY "FLEET_BIND_HOST_1='$FLEET_BIND_HOST' binds to loopback only: the other node cannot reach the engines" ;;
esac
# shellcheck disable=SC1091
source "$REPO_DIR/slurm/fleet_common.sh" || FAIL_EARLY "cannot source slurm/fleet_common.sh"
cd "$REPO_DIR" || FAIL_EARLY "cannot cd to $REPO_DIR"
if [ -n "$DELTA_MODULES" ] && command -v module >/dev/null 2>&1; then module load $DELTA_MODULES || FAIL_EARLY "module load $DELTA_MODULES failed"; fi
unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH; delta_plain_compiler_env
: "${SERVED_MODEL:=$MODEL}"
JOB_DIR="$FLEET_SHARE/component1_$(hostname)"; mkdir -p "$JOB_DIR" || FAIL_EARLY "cannot create $JOB_DIR"
STAGE_DIR="$JOB_DIR"; SERVER_LOG="$JOB_DIR/server.log"
PROBE_PID=""; PROBE_STOP="$FLEET_SHARE/probe_stop_1"; READY=0
remote_exit() {
  local rc=$?
  trap - EXIT
  [ "$rc" -eq 0 ] || [ "$READY" = "1" ] || [ -s "$FLEET_FAIL_FILE" ] || {
    echo "component 1 on $(hostname): ${DELTA_DIE_MSG:-ended with exit status $rc before its engines were up}" > "$FLEET_FAIL_FILE.tmp"
    mv "$FLEET_FAIL_FILE.tmp" "$FLEET_FAIL_FILE"; }
  touch "$PROBE_STOP" 2>/dev/null
  if [ "$rc" -eq 143 ]; then delta_quick_kill; else fleet_engines_down > /dev/null 2>&1 || true; fi
  [ -z "$PROBE_PID" ] || kill "$PROBE_PID" 2>/dev/null || true
  echo "$(date +%T) component 1 ended rc=$rc" >> "$JOB_DIR/job_events.log"
  echo "rc=$rc host=$(hostname) at=$(date +%Y-%m-%dT%H:%M:%S)" > "$FLEET_STOPPED_FILE"
  exit "$rc"
}
trap 'remote_exit' EXIT
trap 'exit 143' TERM INT
RADIX_WHY=$(fleet_radix_problem) || die "component 1: $RADIX_WHY"   # the RADIX of slurm/fleet_common.sh: 0 or 1, before any engine
echo "$(date +%T) component 1: RADIX=$RADIX ENGINE_NEEDS_NO_RADIX=$ENGINE_NEEDS_NO_RADIX" >> "$JOB_DIR/job_events.log"

# ---- 1. names, addresses, GPUs
fleet_net_info "$FLEET_SHARE/netinfo_1.txt"
echo "published address: $PUBLISH_HOST; bind address: $FLEET_BIND_HOST; self-check address: $FLEET_ADVERTISE_HOST" >> "$FLEET_SHARE/netinfo_1.txt"
if [ "$DELTA_ENGINE" = "sglang" ]; then delta_check_shim || die "the CUDA shim '$DELTA_CUDA_SHIM' is missing or incomplete on component 1 (see $JOB_DIR/shim_check.txt)"; fi
delta_inventory || die "hardware check failed on component 1: $(tr '\n' ' ' < "$JOB_DIR/hardware_check.txt" 2>/dev/null | cut -c1-300)"
HW="$(hardware_string)"
log "component 1 on $(hostname): $HW; GPUs $DELTA_GPU_IDS; partition $DELTA_PARTITION"

# ---- 2. ports and the network probe on every one of them
fleet_setup
ports=""; eps=""; i=0
while [ "$i" -lt "$FL_NL" ]; do ports="$ports ${FL_PORT[$i]}"; eps="$eps $PUBLISH_HOST:${FL_PORT[$i]}"; i=$((i + 1)); done
rm -f "$PROBE_STOP" "$JOB_DIR/probe_ready.txt"
"$DELTA_TOOL_PY" "$FLEET_TOOL" probe-serve --host "$FLEET_BIND_HOST" --ports "${ports# }" --model "$SERVED_MODEL" --stop-file "$PROBE_STOP" \
    --ready-file "$JOB_DIR/probe_ready.txt" --max-s "$((FLEET_PROBE_WAIT_S + 300))" > "$JOB_DIR/probe.log" 2>&1 &
PROBE_PID=$!
t0=$(date +%s)
while [ ! -s "$JOB_DIR/probe_ready.txt" ]; do
  kill -0 "$PROBE_PID" 2>/dev/null || die "the network probe could not listen on $FLEET_BIND_HOST ports${ports}: $(tail -2 "$JOB_DIR/probe.log" | tr '\n' ' ')"
  [ $(( $(date +%s) - t0 )) -lt 60 ] || die "the network probe did not start within 60 s"
  sleep 1
done
self_eps=""; i=0; while [ "$i" -lt "$FL_NL" ]; do self_eps="$self_eps $FLEET_ADVERTISE_HOST:${FL_PORT[$i]}"; i=$((i + 1)); done
self_rc=0; self_bad=$(FLEET_REACH_TIMEOUT_S=10 fleet_reach_check "$FLEET_SHARE/probe_self_1.tsv" probe_self $self_eps) || self_rc=$?
{ echo "endpoints${eps}"; echo "node $(hostname)"; echo "bind $FLEET_BIND_HOST"; echo "self_check_failed ${self_bad:--}"; echo "hardware $HW"; } > "$FLEET_PROBE_FILE.tmp"
mv "$FLEET_PROBE_FILE.tmp" "$FLEET_PROBE_FILE"
[ "$self_rc" -eq 0 ] || die "the network probe does not answer even on this node ($self_bad): see $FLEET_SHARE/probe_self_1.tsv"
log "probe up on${eps} (bound to $FLEET_BIND_HOST); waiting for component 0"

# ---- 3. go or stop
t0=$(date +%s)
while [ ! -e "$FLEET_GO_FILE" ]; do
  if [ -e "$FLEET_STOP_FILE" ]; then log "stop before go: component 0 did not reach the probe; no engine started"; exit 0; fi
  [ $(( $(date +%s) - t0 )) -lt "$FLEET_PROBE_WAIT_S" ] || die "no word from component 0 after ${FLEET_PROBE_WAIT_S}s (no $FLEET_GO_FILE)"
  sleep 1
done
touch "$PROBE_STOP"; wait "$PROBE_PID" 2>/dev/null || true; PROBE_PID=""
echo "$(date +%T) probe stopped; component 0 reached every probe port" >> "$JOB_DIR/job_events.log"

# ---- 4. the engines
check_flags_or_die
fleet_pools_row() {   # fleet_pools_row TAG KV MF OK: one row per engine of this candidate in bringup/pools.tsv
  local d i=0 res st pl sp mo
  while [ "$i" -lt "$FL_NL" ]; do
    d="$JOB_DIR/bringup/$1/${FL_NAME[$i]}"
    res=$(sed -n 's/.*result=\([^ ]*\).*/\1/p' "$d/startup.txt" 2>/dev/null | head -1); st=$(sed -n 's/^startup_s=\([0-9]*\).*/\1/p' "$d/startup.txt" 2>/dev/null | head -1)
    pl=$(sed -n 's/^max_total_num_tokens=//p' "$d/pool.txt" 2>/dev/null | head -1)
    sp=$(awk -F'\t' -v w="after_start_$1" -v e="${FL_NAME[$i]}" '$1 == w && $2 == e { print $8 }' "$JOB_DIR/memory_margin.tsv" 2>/dev/null | head -1)
    mo=$(awk -F'\t' -v w="after_start_$1" -v e="${FL_NAME[$i]}" '$1 == w && $2 == e { print $9 }' "$JOB_DIR/memory_margin.tsv" 2>/dev/null | head -1)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "${3:-default}" "${FL_NAME[$i]}" "${FL_GPU[$i]}" "${res:-none}" "${st:--}" "${pl:-NONE}" "${sp:--}" "${mo:--}" "$4" >> "$JOB_DIR/bringup/pools.tsv"
    i=$((i + 1))
  done
}
case "$MODE" in
  fleet_het_smoke)
    mkdir -p "$JOB_DIR/bringup"; chosen=""
    printf 'candidate\tkv_tokens\tmem_fraction\tengine\tgpu\tresult\tstartup_s\tpool_tokens\tspare_mib_after_start\tmargin_ok\tcandidate_ok\n' > "$JOB_DIR/bringup/pools.tsv"
    for cand in $FLEET_POOL_LIST; do
      kv="${cand%%:*}"; mf=""; case "$cand" in *:*) mf="${cand#*:}" ;; esac; tag="kv$kv${mf:+_mf$mf}"
      [ ! -e "$FLEET_STOP_FILE" ] || { log "stop file during the bring-up"; exit 0; }
      i=0; while [ "$i" -lt "$FL_NL" ]; do FL_KV[$i]="$kv"; FL_MF[$i]="$mf"; i=$((i + 1)); done
      bad=0; fleet_engines_up "$JOB_DIR/bringup/$tag" || bad=$?
      sleep 5
      mrc=0; fleet_margin "after_start_$tag" || mrc=$?
      ok=1; [ "$bad" -eq 0 ] && [ "$mrc" -eq 0 ] || ok=0
      i=0; while [ "$i" -lt "$FL_NL" ]; do
        pl=$(sed -n 's/^max_total_num_tokens=//p' "$JOB_DIR/bringup/$tag/${FL_NAME[$i]}/pool.txt" 2>/dev/null | head -1)
        [ "$kv" = "native" ] || [ "$pl" = "$kv" ] || ok=0
        i=$((i + 1))
      done
      fleet_pools_row "$tag" "$kv" "$mf" "$([ "$ok" = 1 ] && echo yes || echo no)"
      log "component 1 candidate $tag: $([ "$ok" = 1 ] && echo PASSED || echo failed) ($bad engines not up, margin rc=$mrc)"
      if [ "$ok" = 1 ]; then chosen="$cand"; break; fi
      fleet_engines_down || die "a GPU of component 1 is still held after stopping the engines of candidate $tag"
    done
    echo "chosen=${chosen:-none}" > "$JOB_DIR/bringup/chosen.txt"
    [ -n "$chosen" ] || die "no candidate pool of FLEET_POOL_LIST_1 ($FLEET_POOL_LIST) passed on every engine of component 1 (see $JOB_DIR/bringup/pools.tsv)" ;;
  fleet_het_run)
    bad=0; fleet_engines_up "$JOB_DIR/engines" first || bad=$?
    [ "$bad" -eq 0 ] || die "$bad engine(s) of component 1 did not start (see $JOB_DIR/engines/*/startup.txt)"
    fleet_margin after_start || log "WARNING: the memory margin of component 1 is below ${FLEET_MIN_SPARE_MIB} MiB on a card (memory_margin.tsv)" ;;
  *) die "component 1 runs MODE=fleet_het_smoke|fleet_het_run, got '$MODE'" ;;
esac

# ---- 5. publish the engines, wait for the stop
{ printf 'name\tendpoint\tgpu\tnode\thardware\n'
  i=0; while [ "$i" -lt "$FL_NL" ]; do
    printf '%s\t%s\t%s\t%s\t%s\n' "${FL_NAME[$i]}" "$PUBLISH_HOST:${FL_PORT[$i]}" "${FL_GPU[$i]}" "$(hostname)" "$HW"; i=$((i + 1)); done
} > "$FLEET_EP_FILE.tmp"
mv "$FLEET_EP_FILE.tmp" "$FLEET_EP_FILE"; READY=1
log "component 1: engines up at${eps}; waiting for $FLEET_STOP_FILE"
while [ ! -e "$FLEET_STOP_FILE" ]; do
  i=0; while [ "$i" -lt "$FL_NL" ]; do
    if [ -n "${FL_PID[$i]:-}" ] && ! kill -0 "${FL_PID[$i]}" 2>/dev/null; then
      echo "$(date +%T) engine ${FL_NAME[$i]} of component 1 is no longer running" >> "$JOB_DIR/job_events.log"; FL_PID[$i]=""
      # told to component 0, which refuses every later run (fleet_run_one reads FLEET_REMOTE_DEAD_FILE)
      [ -z "${FLEET_DEAD_FILE:-}" ] || echo "$(date +%T) engine ${FL_NAME[$i]} of component 1 ($(hostname)) died after it was up" >> "$FLEET_DEAD_FILE"
    fi
    i=$((i + 1))
  done
  sleep "$FLEET_REMOTE_POLL_S"
done
log "component 1: stop file seen; stopping the engines"
exit 0

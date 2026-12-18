#!/usr/bin/env bash
# The Delta job path: bring-up (B0) and the speed-check reference (C0). Sourced by slurm/delta_job.sbatch AFTER its guard, never
# run alone. NEW files only: it sources slurm/common.sh and slurm/engine_sglang_tp.sh (which sources slurm/engine_sglang.sh)
# unchanged and replaces only the functions named in "OVERRIDES" below. What each mode does and leaves, every variable, and
# the NOT VERIFIED items: notes/DELTA_BRINGUP_2026-11-14.md.
#
# One job = one whole node of one partition. Modes (variable MODE):
#   b0_env   banner, sampler, Part G, torch/CUDA/sglang report, engine --help and flag check; no engine is started
#   b0_tp    for each TP in TP_LIST: engine up, pool.txt, Part P, a short closed-population smoke, Part P, engine down
#   b0_cost  one engine at COST_TP, pool.txt, Part P, the cost-model micro-sweep, Part P
#   c0       Part G only (start, a long warm burn, end): the reference of the speed check
#   runlist  the runs of ONE named job of ONE committed run list (runlists/*.jsonl), each on a fresh engine and each followed by the
#            same after-run check; slurm/delta_runlist.sh (sourced at the end of this file), notes/DELTA_BRINGUP_2026-11-14.md Sec. 14
# Every mode ends with ONE closing line "DELTA_JOB_END ..." that says what finished and what failed.
#
# Keep bash-3.2 compatible, as common.sh is (no mapfile, no associative arrays).

set -u -o pipefail

# What the submission itself put into the environment, taken BEFORE the defaults below fill every variable: MODE=runlist reads its engine
# settings, pool, context length, model and sampler interval from the list's header and refuses a variable that was set and disagrees
# (slurm/delta_runlist.sh). A variable that is unset or empty is not recorded.
for _v in MODEL HF_REVISION KV_TOKENS MEM_FRACTION CONTEXT_LEN POLICY REFRESH ENGINE_EXTRA_ARGS SAMPLE_S TIME_MARGIN_S GAP_S PROBE_N \
          PROBE_TOKENS BURN_SIZE BURN_WARMUP_S BURN_DURATION_S BURN_ALONE DELTA_GPU_LIST GEN_EXTRA \
          OUTPUT_FEEDBACK REQUEST_TOKEN_IDS ATTN_BACKEND RUN_TAG LPM_INF \
          IDLE_S HEALTH_TIMEOUT_S PROBE_LOG_WAIT_S PROBE_EACH_S BURN_SMI_INTERVAL_S HEALTH_POLL_S DELTA_RL_STATE_ROOT \
          REMAINING_S_OVERRIDE FLUSH_TRIES FLUSH_RETRY_S FLUSH_CURL_MAX_S FLUSH_METHOD HEALTH_CURL_MAX_S DELTA_FREE_WAIT_S DELTA_HW_REF DELTA_SMI \
          DELTA_TOOL_PY DELTA_BURN_PY; do
  eval "if [ -n \"\${$_v:-}\" ]; then DELTA_ENVSET_$_v=\"\${$_v}\"; fi"
done
unset _v

# ======================================================================================================== VARIABLES
# Every default of the Delta path is in this block. The two roots below are the ONLY places that name a storage path.
: "${DELTA_ROOT:=/projects/bjup/trap}"        # the clone ($DELTA_ROOT/repo) and the environments ($DELTA_ROOT/envs/*)
: "${DELTA_WORK:=/work/nvme/bjup/trap}"       # the model cache, the compile caches and the run output
: "${DELTA_PARTITION:=gpuA100x4}"
: "${DELTA_ACCOUNT:=}"                        # required; the sbatch guard refuses an empty one and any that does not end in -gpu
: "${DELTA_TIME_LIMIT:=}"                     # required; must equal the --time of the submission (the guard compares)
: "${DELTA_NGPUS:=}"                          # GPUs of the node; empty = the number after the "x" in the partition name
: "${DELTA_HW_REF:=}"                         # optional shell pattern for "name, memory.total" of the GPUs (not known before the first job)
: "${DELTA_ENGINE:=sglang}"                   # sglang | mock (mock: tests on a PC only)
: "${DELTA_ENV_ENGINE:=$DELTA_ROOT/envs/sglang}"
: "${DELTA_ENV_GEN:=$DELTA_ROOT/envs/swapp}"   # the load-generator and analysis environment on Delta; its python runs the stdlib helpers
: "${DELTA_HF_HOME:=$DELTA_WORK/hf}"
: "${DELTA_CACHE:=$DELTA_WORK/cache}"
: "${DELTA_CUDA_SHIM:=$DELTA_ROOT/cuda_shim}"
: "${DELTA_RESULTS:=$DELTA_WORK/results}"
DELTA_RL_STATE_ROOT_REGISTERED=/work/nvme/bjup/trap/results   # a CONSTANT of the script: the results root where the markers of every registered list live
: "${DELTA_RL_STATE_ROOT:=$DELTA_RL_STATE_ROOT_REGISTERED}"     # MODE=runlist: the job refuses any other results root (DELTA_RESULTS or DELTA_WORK moved); for a strict list a submission may not
                                                              # set this variable to anything but the constant (slurm/delta_runlist.sh delta_rl_pin_rules; only the mock engine of a test may)
: "${DELTA_MODULES:=}"                        # blank-separated modules to load first; empty = none (no module name is assumed)
: "${DELTA_SMI:=nvidia-smi}"                      # the program the python helpers call (a test points it at a stand-in)
: "${NET_CHECK_URLS:=https://huggingface.co https://pypi.org}"

: "${MODE:=}"                                 # b0_env | b0_tp | b0_cost | c0 | runlist
: "${MODEL:=Qwen/Qwen2.5-7B-Instruct}"
DELTA_MODEL_7B="Qwen/Qwen2.5-7B-Instruct"
DELTA_MODEL_7B_REV="a09a35458c702b33eeacc393d103063234e8bc28"
DELTA_MODEL_14B="Qwen/Qwen2.5-14B-Instruct"   # its cache is NOT the default one: DELTA_HF_HOME=/work/nvme/bjup/trap/hf14 (DELTA_GUIDE line 3)
DELTA_MODEL_14B_REV="cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
: "${TP_LIST:=1}"                             # b0_tp: the TP degrees, each in {1,2,4}, one engine start each
: "${DELTA_GPU_LIST:=}"                       # b0_tp with ONE degree: the GPU indices to use; default the first TP of the node
: "${COST_TP:=4}"                             # b0_cost
: "${KV_TOKENS:=native}"                      # a number caps the pool (--max-total-tokens); native = the engine sizes it
: "${MEM_FRACTION:=}"                         # empty = the engine's own default
: "${ENGINE_EXTRA_ARGS:=}"                    # blank-separated words appended to the engine's command line (e.g. "--load-format mistral"); a word cannot contain a blank (the launcher switches globbing off, so a * or ? is a plain character); every word that starts with -- must be in the engine's --help
: "${CONTEXT_LEN:=49152}"
: "${POLICY:=fcfs}"; : "${REFRESH:=1}"
: "${HEALTH_TIMEOUT_S:=1800}"                 # the engine's start-up time limit
: "${HEALTH_POLL_S:=5}"                       # the pause between two health requests of a start-up wait (MODE=runlist)
: "${STARTUP_ALLOW_S:=600}"                   # what the time budget plans for one start-up (not a limit)
: "${TIME_MARGIN_S:=300}"
: "${GAP_S:=60}"                              # drain time after a run, before the flush
: "${IDLE_S:=10}"                             # settle time before a flush that precedes a probe
: "${POP:=8}"; : "${SMOKE_S:=180}"            # b0_tp smoke: closed population and duration
: "${OUTPUT_FEEDBACK:=server}"
: "${STRICT_FLUSH:=0}"                        # bring-up reports a failed start-state check, it does not abort
: "${STRICT_FLAGS:=1}"
: "${SAMPLE_S:=5}"
: "${BURN_SIZE:=8192}"; : "${BURN_WARMUP_S:=5}"; : "${BURN_DURATION_S:=20}"; : "${BURN_ALONE:=0}"
: "${BURN_SMI_INTERVAL_S:=1}"
: "${C0_TOTAL_S:=900}"                        # c0: the whole burning time, start check + warm phase + end check
: "${PROBE_N:=8}"; : "${PROBE_TOKENS:=8192}"; : "${PROBE_LOG_WAIT_S:=2}"; : "${PROBE_EACH_S:=10}"
: "${COST_BUDGET_S:=1200}"; : "${COST_ARGS:=}"
: "${COST_MIN_S:=300}"                        # b0_cost: the least sweep time worth an engine start (the time budget keeps this much)
: "${AFTER_BURN_ALLOW_S:=120}"
# ================================================================================================ end VARIABLES

REPO_DIR="${REPO_DIR:-${DELTA_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}}"
source "$REPO_DIR/slurm/common.sh"

# ---- the names the shared glue and the engine files read
export ENV_SGLANG="$DELTA_ENV_ENGINE" ENV_GEN="$DELTA_ENV_GEN" HF_HOME="$DELTA_HF_HOME" XDG_CACHE_HOME="$DELTA_CACHE"
export CUDA_HOME_SHIM="$DELTA_CUDA_SHIM" RESULTS_ROOT="$DELTA_RESULTS"
export MODEL KV_TOKENS CONTEXT_LEN POLICY REFRESH OUTPUT_FEEDBACK STRICT_FLUSH STRICT_FLAGS MEM_FRACTION ENGINE_EXTRA_ARGS
export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [ -z "${HF_REVISION:-}" ] && [ "$MODEL" = "$DELTA_MODEL_7B" ]; then HF_REVISION="$DELTA_MODEL_7B_REV"; fi
if [ -z "${HF_REVISION:-}" ] && [ "$MODEL" = "$DELTA_MODEL_14B" ]; then HF_REVISION="$DELTA_MODEL_14B_REV"; fi
HF_REVISION="${HF_REVISION:-}"; export HF_REVISION
SEEDS=0; GAP_S="$GAP_S"; export SEEDS GAP_S
ENGINE_LABEL="delta-${MODE:-none}"; export ENGINE_LABEL MODE
: "${DELTA_TOOL_PY:=$ENV_GEN/bin/python}"      # stdlib-only helpers (python 3.9 or later)
: "${DELTA_BURN_PY:=$ENV_SGLANG/bin/python}"   # needs torch
DELTA_TOOLS="$REPO_DIR/slurm/delta"
case "$DELTA_ENGINE" in
  sglang|mock) source "$REPO_DIR/slurm/engine_${DELTA_ENGINE}_tp.sh" ;;
  *) echo "FATAL: DELTA_ENGINE must be sglang or mock, got '$DELTA_ENGINE'" >&2; exit 2 ;;
esac
# the HF cache is offline unless the job is told otherwise (the compute nodes' internet is not known)
export HF_HUB_OFFLINE="${DELTA_HF_OFFLINE:-1}"

# ================================================================================================ OVERRIDES
# die: as common.sh's, and it remembers the message for the closing line.
DELTA_DIE_MSG=""
die() { DELTA_DIE_MSG="$*"; echo "FATAL: $*" >&2; exit 1; }
# delta_refuse: the job is refused (exit status 2, closing line status=refused): the submission and the list do not agree.
delta_refuse() { DELTA_REFUSED=1; DELTA_DIE_MSG="$*"; echo "REFUSED: $*" >&2; exit 2; }
# hardware_string: every GPU of the node, from the inventory the job wrote ("name, memory x N"); common.sh's read GPU 0 only.
hardware_string() {
  if [ -s "${JOB_DIR:-/nonexistent}/hardware_string.txt" ]; then head -1 "$JOB_DIR/hardware_string.txt"; else echo "unknown hardware"; fi
}

# ================================================================================================ steps and the closing line
DELTA_DONE=""; DELTA_FAILED=""; DELTA_CLOSED=0; DELTA_REFUSED=0
DELTA_REFUSE_REASON=""   # a refusal that has a name the PC reader looks for (node_excluded node=..., node_used node=..., slow_at_start node=...): the closing line says it
DELTA_LAST_STEP="none"
delta_step() {   # delta_step NAME COMMAND...: run, record, never end the job (die inside still does)
  local name="$1" rc=0; shift
  DELTA_LAST_STEP="$name"
  log "step $name: start"
  "$@" || rc=$?
  if [ "$rc" -eq 0 ]; then DELTA_DONE="$DELTA_DONE $name"; else DELTA_FAILED="$DELTA_FAILED $name(rc=$rc)"; fi
  echo "$(date +%T) step $name rc=$rc" >> "${JOB_DIR:-/dev/null}/job_events.log"
  return "$rc"
}
delta_closing() {   # delta_closing EXIT_CODE: the one closing line
  [ "$DELTA_CLOSED" = "0" ] || return 0
  DELTA_CLOSED=1
  local rc="$1" status="ok" line
  [ "$rc" -eq 0 ] && [ -z "$DELTA_FAILED" ] || status="failed"
  [ "$rc" -eq 143 ] && status="killed"
  [ "${DELTA_REFUSED:-0}" = "1" ] && status="refused"
  local died=""; [ "$rc" -ne 0 ] && died=" exit=$rc last_step=$DELTA_LAST_STEP${DELTA_DIE_MSG:+ fatal=\"$DELTA_DIE_MSG\"}"
  local rs="${SLURM_RESTART_COUNT:-0}" restarts=""
  case "$rs" in ''|*[!0-9]*) rs=0 ;; esac
  [ "$rs" -gt 0 ] && restarts=" restarts=$rs"      # only a job that was started again says so; the other fields keep their places
  local why=""; [ -z "${DELTA_REFUSE_REASON:-}" ] || why=" reason=$DELTA_REFUSE_REASON"
  local runs=""   # MODE=runlist adds, at the end, the runs this job's list names and the runs that carry a done marker
  if [ "${MODE:-}" = "runlist" ] && declare -F delta_rl_counts >/dev/null; then runs=" $(delta_rl_counts)"; fi
  line="DELTA_JOB_END mode=${MODE:-none} job=${SLURM_JOB_ID:-none} status=$status finished=[${DELTA_DONE# }] failed=[${DELTA_FAILED# }]$restarts$died$why$runs"
  echo "$line"
  [ -d "${JOB_DIR:-/nonexistent}" ] && { echo "$line" > "$JOB_DIR/closing.txt"; echo "$(date +%T) closing line written (status=$status)" >> "$JOB_DIR/job_events.log"; }
  return 0
}

# ================================================================================================ GPUs: inventory, sampler, burn
delta_expected_gpus() {
  if [ -n "$DELTA_NGPUS" ]; then echo "$DELTA_NGPUS"; return 0; fi
  # the number after the "x" of the partition name with a -interactive or -preempt suffix removed; else what Slurm says
  local base n; base=$(echo "$DELTA_PARTITION" | sed -e 's/-interactive$//' -e 's/-preempt$//')
  n=$(echo "$base" | sed -n 's/^gpu[A-Za-z0-9]*x\([0-9][0-9]*\)$/\1/p')
  [ -n "$n" ] || n=$(echo "${SLURM_GPUS_ON_NODE:-}" | sed -n 's/^\([0-9][0-9]*\)$/\1/p')
  echo "$n"
}

delta_inventory() {   # the GPU table of this node, the equality check, DELTA_GPU_IDS
  command -v nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi: not found" > "$JOB_DIR/hardware_check.txt"; return 1; }
  nvidia-smi --help-query-gpu > "$JOB_DIR/nvidia_smi_help_query_gpu.txt" 2>&1 || echo "nvidia-smi --help-query-gpu failed" >&2
  local inv n
  "$DELTA_TOOL_PY" "$DELTA_TOOLS/gpu_fields.py" resolve --set inventory --smi "$DELTA_SMI" --help-file "$JOB_DIR/nvidia_smi_help_query_gpu.txt" \
      --out-fields "$JOB_DIR/gpu_fields_inventory.txt" --report "$JOB_DIR/gpu_fields_report.txt" 2>"$JOB_DIR/helper_resolve_inventory.err" \
      || { echo "no inventory fields could be resolved; the helper's own error is in $JOB_DIR/helper_resolve_inventory.err: $(head -c 300 "$JOB_DIR/helper_resolve_inventory.err" | tr '\n' ' ')" > "$JOB_DIR/hardware_check.txt"; return 1; }
  inv=$(cat "$JOB_DIR/gpu_fields_inventory.txt")
  nvidia-smi --query-gpu="$inv" --format=csv > "$JOB_DIR/gpu_inventory.csv" 2>"$JOB_DIR/gpu_inventory.err" || { echo "the inventory query failed: $(head -1 "$JOB_DIR/gpu_inventory.err")" > "$JOB_DIR/hardware_check.txt"; return 1; }
  n=$(delta_expected_gpus)
  [ -n "$n" ] || { echo "the number of GPUs of the node is unknown: set DELTA_NGPUS (partition '$DELTA_PARTITION')" > "$JOB_DIR/hardware_check.txt"; return 1; }
  "$DELTA_TOOL_PY" "$DELTA_TOOLS/gpu_fields.py" check-inventory --file "$JOB_DIR/gpu_inventory.csv" --expect-n "$n" --ref "$DELTA_HW_REF" \
      --out "$JOB_DIR/hardware_check.txt" --hw-out "$JOB_DIR/hardware_string.txt" > /dev/null 2>"$JOB_DIR/helper_check_inventory.err" \
      || { echo "the helper's stderr is in $JOB_DIR/helper_check_inventory.err: $(head -c 300 "$JOB_DIR/helper_check_inventory.err" | tr '\n' ' ')" >> "$JOB_DIR/hardware_check.txt"; return 1; }
  head -1 "$JOB_DIR/gpu_inventory.csv" | grep -q '^index' || { echo "the inventory has no index column" >> "$JOB_DIR/hardware_check.txt"; return 1; }
  DELTA_GPU_IDS=$(awk -F', *' 'NR > 1 { print $1 }' "$JOB_DIR/gpu_inventory.csv" | tr -d ' \r' | paste -sd, -)
  echo "$DELTA_GPU_IDS" > "$JOB_DIR/gpu_ids.txt"
  return 0
}

DELTA_SAMPLER_PID=""
delta_sampler_start() {
  local f
  "$DELTA_TOOL_PY" "$DELTA_TOOLS/gpu_fields.py" resolve --set sampler --smi "$DELTA_SMI" --help-file "$JOB_DIR/nvidia_smi_help_query_gpu.txt" \
      --out-fields "$JOB_DIR/gpu_fields_sampler.txt" --report "$JOB_DIR/gpu_fields_report.txt" 2>"$JOB_DIR/helper_resolve_sampler.err" \
      || { log "sampler: no field could be resolved; no GPU state is sampled (the helper's stderr is in $JOB_DIR/helper_resolve_sampler.err)"; return 1; }
  f=$(cat "$JOB_DIR/gpu_fields_sampler.txt")
  echo "$f" > "$JOB_DIR/gpu_state.csv"
  : > "$JOB_DIR/sampler_errors.txt"
  # The loop never exits on a failed sample: it logs the failure and goes on.
  ( while :; do
      nvidia-smi --query-gpu="$f" --format=csv,noheader >> "$JOB_DIR/gpu_state.csv" 2>>"$JOB_DIR/sampler_errors.txt" \
        || echo "$(date +%T) sample failed" >> "$JOB_DIR/sampler_errors.txt"
      sleep "$SAMPLE_S"
    done ) &
  DELTA_SAMPLER_PID=$!
  log "GPU state sampler pid $DELTA_SAMPLER_PID every ${SAMPLE_S}s: $f"
}
delta_sampler_stop() {
  if [ -n "$DELTA_SAMPLER_PID" ]; then kill "$DELTA_SAMPLER_PID" 2>/dev/null || true; wait "$DELTA_SAMPLER_PID" 2>/dev/null || true; DELTA_SAMPLER_PID=""; fi
}

delta_burn_fields() {   # the sampler's fields without the identifiers
  tr ',' '\n' < "$JOB_DIR/gpu_fields_sampler.txt" 2>/dev/null | grep -v -E '^(timestamp|index|pci\.bus_id)$' | paste -sd, - || true
}
# Part G, "start" and "end": the same code path, the same size and duration, every GPU together (plus alone if BURN_ALONE=1).
delta_burn() {   # delta_burn WHEN [DURATION_S [WARMUP_S]]
  local when="$1" dur="${2:-$BURN_DURATION_S}" warm="${3:-$BURN_WARMUP_S}" phases="together"
  [ "$BURN_ALONE" = "1" ] && phases="together,alone"
  "$DELTA_BURN_PY" "$DELTA_TOOLS/burn_gpu.py" --when "$when" --out "$JOB_DIR/speedcheck_G_${when}.json" --gpu-ids "$DELTA_GPU_IDS" \
      --phases "$phases" --size "$BURN_SIZE" --warmup-s "$warm" --duration-s "$dur" --smi "$DELTA_SMI" \
      --smi-fields "$(delta_burn_fields)" --smi-interval-s "$BURN_SMI_INTERVAL_S" --sync-dir "$JOB_DIR/burn_sync_$when"
}
delta_burn_planned_s() { local n; n=$(echo "$DELTA_GPU_IDS" | tr ',' '\n' | grep -c .); local one=$((BURN_WARMUP_S + BURN_DURATION_S + 60)); [ "$BURN_ALONE" = "1" ] && one=$((one + n * (BURN_WARMUP_S + BURN_DURATION_S + 30))); echo "$one"; }

DELTA_END_PENDING=0
delta_end_burn() {   # Part G at the end of the job, once, with the engine stopped and the GPUs free
  [ "$DELTA_END_PENDING" = "1" ] || return 0
  DELTA_END_PENDING=0
  delta_free_gpus || log "WARNING: a GPU is still held by a process; the end check runs anyway and says so in the sampler"
  delta_step partG_end delta_burn end
}

# ================================================================================================ the engine
delta_pids_below() {   # all descendants of a pid, if pgrep exists
  command -v pgrep >/dev/null 2>&1 || return 0
  local c; for c in $(pgrep -P "$1" 2>/dev/null); do echo "$c"; delta_pids_below "$c"; done
}
delta_free_gpus() {   # after stop_server: no compute process may hold a GPU; kill what is left (the node is ours alone)
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  GPU_FREE_WAIT_S="${DELTA_FREE_WAIT_S:-30}" wait_gpu_free && return 0
  local p; for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' \r'); do kill "$p" 2>/dev/null || true; done
  sleep 5
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' \r'); do kill -9 "$p" 2>/dev/null || true; done
  GPU_FREE_WAIT_S=60 wait_gpu_free
}
delta_engine_down() {
  local kids=""
  [ -n "${SERVER_PID:-}" ] && kids=$(delta_pids_below "$SERVER_PID")
  stop_server
  local p; for p in $kids; do kill "$p" 2>/dev/null || true; done
  delta_free_gpus
}
# delta_log_lines FILE: the log with one engine message per line. The engine's progress bars end in a carriage return or in no line
# break at all, so the message of one rank (for example "Load weight end") can sit behind a bar on the same line (job 24027216,
# tp4/server.log line 61): every carriage return and every "[date time ...]" stamp starts a new line here.
delta_log_lines() {
  awk '{ gsub(/\r/, "\n"); gsub(/\[20[0-9][0-9]-[0-9][0-9]-[0-9][0-9] [0-9:]+[^]]*\]/, "\n&"); print }' "$1"
}
# delta_server_arg_value FILE NAME: the first value of one engine argument as the log prints it, either as an entry of the Python
# dictionary of SGLang 0.5.22 ('NAME': 0.656) or as NAME=value (the older form); empty if the log has neither
delta_server_arg_value() {
  grep -a -o -m1 -E "$2'?(=|: *)[^,)} ]*" "$1" 2>/dev/null | head -1 | sed -E "s/^$2'?(=|: *)//"
}
delta_write_pool() {   # pool.txt: the engine's own pool line and what its log says about memory per GPU
  local pool; pool=$(engine_pool_tokens)
  {
    echo "# pool lines of the engine at TP=$TP on GPUs $GPU_LIST, KV_TOKENS=${KV_TOKENS:-native}, MEM_FRACTION=${MEM_FRACTION:-engine default}"
    echo "# source $SERVER_LOG; the matching is by text; the lines SGLang 0.5.22 prints under TP are known from the jobs of 2026-11-15 and 2026-11-16 (the server arguments as a dictionary, and one weight-loading line and one pool line for each rank); every line below is verbatim"
    echo "max_total_num_tokens=${pool:-NONE_FOUND}"
    echo "mem_fraction_static (from the server_args line of the log)=$(delta_server_arg_value "$SERVER_LOG" mem_fraction_static)"
    delta_log_lines "$SERVER_LOG" | grep -a -i -E 'max_total_num_tokens|KV Cache is allocated|mem usage|avail mem|available_gpu_mem|Memory pool|Load weight end|#tokens' | cut -c1-400 | head -200
  } > "$STAGE_DIR/pool.txt"
  [ -n "$pool" ] || { log "pool.txt: the log has no max_total_num_tokens line"; return 1; }
  log "engine pool: $pool tokens (tp=$TP, KV_TOKENS=${KV_TOKENS:-native})"
}
# The engine may take HEALTH_TIMEOUT_S to come up, but never more than the wall time left minus what must still run after it
# (DELTA_AFTER_START_S, set by the mode) and the margin: a slow start must not run the job into its time limit and lose the end check.
DELTA_AFTER_START_S=0
delta_health_limit() {   # prints the start-up limit in seconds for this start
  local rem cap="$HEALTH_TIMEOUT_S" room; rem=$(remaining_seconds)
  if [ -n "$rem" ]; then room=$((rem - DELTA_AFTER_START_S - TIME_MARGIN_S)); [ "$room" -lt "$cap" ] && cap="$room"; fi
  echo "$cap"
}
delta_engine_up() {   # delta_engine_up TP GPU_LIST STAGE_DIR: start, wait, record start-up time and the pool line; returns 3 if skipped for time
  TP="$1"; GPU_LIST="$2"; STAGE_DIR="$3"; mkdir -p "$STAGE_DIR"
  SERVER_LOG="$STAGE_DIR/server.log"
  local lim need; lim=$(delta_health_limit); need="$STARTUP_ALLOW_S"; [ "$HEALTH_TIMEOUT_S" -lt "$need" ] && need="$HEALTH_TIMEOUT_S"
  if [ "$lim" -lt "$need" ]; then
    log "engine start for TP=$TP skipped: the start-up limit the wall time leaves is ${lim}s, the plan needs ${need}s"
    echo "$(date +%T) engine start tp=$TP skipped: limit ${lim}s < ${need}s" >> "$JOB_DIR/job_events.log"
    DELTA_FAILED="$DELTA_FAILED tp${TP}_not_started_time(limit=${lim}s)"
    return 3
  fi
  log "engine start-up limit: ${lim}s (HEALTH_TIMEOUT_S=$HEALTH_TIMEOUT_S, wall time left $(remaining_seconds)s, reserved after the start ${DELTA_AFTER_START_S}s, margin ${TIME_MARGIN_S}s)"
  local t0; t0=$(date +%s)
  echo "$(date +%T) launch tp=$TP gpus=$GPU_LIST" >> "$JOB_DIR/job_events.log"
  launch_engine
  wait_health "$BASE_URL$HEALTH_PATH" "$lim"
  echo "startup_s=$(( $(date +%s) - t0 )) tp=$TP model=$MODEL" >> "$STAGE_DIR/startup.txt"
  if declare -F engine_post_health_check >/dev/null; then engine_post_health_check || die "engine post-health check failed (see $SERVER_LOG)"; fi
  verify_served_model
  delta_step "tp${TP}_engine_up" true
  delta_step "tp${TP}_pool" delta_write_pool
}
delta_idle_flush() { sleep "$IDLE_S"; reset_and_verify; echo "$(date +%T) idle and flushed: verified=$START_VERIFIED" >> "$JOB_DIR/job_events.log"; }
delta_probe() {   # delta_probe RUN WHEN [LINES_OUT]: Part P; a third argument sends the engine's prefill lines to that (sealed) file, not into the P file
  "$DELTA_TOOL_PY" "$DELTA_TOOLS/probe_prefill.py" --base-url "$BASE_URL" --model "$SERVED_MODEL" \
      --out "$JOB_DIR/speedcheck_P_${1}_${2}.json" --run "$1" --when "$2" --n "$PROBE_N" --tokens "$PROBE_TOKENS" \
      --server-log "$SERVER_LOG" --log-wait-s "$PROBE_LOG_WAIT_S" ${3:+--engine-lines-out "$3"}
}
delta_probe_planned_s() { echo $((PROBE_N * PROBE_EACH_S + PROBE_LOG_WAIT_S + IDLE_S + 60)); }

# ================================================================================================ the modes
delta_gpu_list_for() {   # first TP indices of the node, or DELTA_GPU_LIST (single degree)
  local tp="$1" n
  n=$(echo "$DELTA_GPU_IDS" | tr ',' '\n' | grep -c .)
  [ "$tp" -le "$n" ] || die "TP=$tp needs $tp GPUs, the node has $n"
  if [ -n "$DELTA_GPU_LIST" ]; then
    [ "$(echo "$TP_LIST" | wc -w | tr -d ' ')" = "1" ] || die "DELTA_GPU_LIST is for a TP_LIST with ONE degree"
    [ "$(echo "$DELTA_GPU_LIST" | tr ',' '\n' | grep -c .)" = "$tp" ] || die "DELTA_GPU_LIST='$DELTA_GPU_LIST' does not hold $tp GPUs"
    echo "$DELTA_GPU_LIST"
  else echo "$DELTA_GPU_IDS" | cut -d, -f1-"$tp"; fi
}

mode_b0_env() {
  delta_step env_report "$DELTA_BURN_PY" "$DELTA_TOOLS/env_report.py" --out "$JOB_DIR/env_report.json"
  delta_step engine_flags delta_flag_check
  delta_step nvidia_smi_q bash -c "nvidia-smi -q > '$JOB_DIR/nvidia_smi_q.txt' 2>&1; nvidia-smi topo -m > '$JOB_DIR/nvidia_smi_topo.txt' 2>&1"
  delta_step slurm_context delta_slurm_context
  delta_step node_facts delta_node_facts
  delta_step internet delta_internet_check
}
delta_flag_check() {
  local rc=0
  check_engine_flags > "$JOB_DIR/flag_check.txt" 2>&1 || rc=$?
  cat "$JOB_DIR/flag_check.txt"
  return "$rc"
}
delta_slurm_context() {
  { echo "## scontrol show job"; scontrol show job "${SLURM_JOB_ID:-0}" 2>&1 | head -60
    echo "## scontrol show node"; scontrol show node "$(hostname)" 2>&1 | head -60
    echo "## scontrol show config (kill and time-limit settings: KillWait decides how long the closing line has after SIGTERM)"
    scontrol show config 2>&1 | grep -i -E 'KillWait|UnkillableStepTimeout|OverTimeLimit|SelectTypeParameters|ProctrackType|TaskPlugin' 
    echo "## squeue"; squeue -h -j "${SLURM_JOB_ID:-0}" -o '%i %P %a %l %L %S %e' 2>&1; } > "$JOB_DIR/slurm_context.txt" 2>&1
  return 0
}
delta_node_facts() {
  { echo "## cpu"; delta_cpu_model; echo "## memory"; grep -E 'MemTotal|MemAvailable' /proc/meminfo 2>/dev/null
    echo "## libcuda"; ldconfig -p 2>/dev/null | grep -i libcuda
    echo "## df"; df -h "$DELTA_ROOT" "$DELTA_WORK" 2>&1
    echo "## module list"; if command -v module >/dev/null 2>&1; then module list 2>&1; else echo "no module command"; fi
    echo "## ulimit -n"; ulimit -n; } > "$JOB_DIR/node_facts.txt" 2>&1
  return 0
}
delta_internet_check() {
  local u code
  : > "$JOB_DIR/internet.txt"
  for u in $NET_CHECK_URLS; do
    code=$(curl -s -m 15 -o /dev/null -I -w '%{http_code}' "$u" 2>/dev/null) || code=000
    echo "$u http_code=$code" >> "$JOB_DIR/internet.txt"
  done
  cat "$JOB_DIR/internet.txt"
  return 0   # an answer of 000 is a fact about the node, not a failure of the job
}

# delta_smoke_summary LABEL SRC DST: one plain line (and a WARNING line if requests ended in an error) from what the load generator
# printed in SRC, to the job log and to DST. It only reports: a missing or unreadable result is said so, and the step's pass or fail
# is decided elsewhere (bring-up reports and does not abort).
delta_smoke_summary() {
  local label="$1" src="$2" dst="$3" rc=0
  "$DELTA_TOOL_PY" "$DELTA_TOOLS/smoke_summary.py" --label "$label" --file "$src" > "$dst" 2> "$JOB_DIR/helper_smoke_summary.err" || rc=$?
  if [ "$rc" -ne 0 ] && [ "$rc" -ne 3 ]; then
    echo "smoke $label: the summary helper failed (rc=$rc; its stderr is in $JOB_DIR/helper_smoke_summary.err); the generator's output is in $src" > "$dst"
  fi
  cat "$dst"
  return 0
}

mode_b0_tp() {
  local tp gl
  for tp in $TP_LIST; do
    if ! delta_time_left_for "$(( STARTUP_ALLOW_S + 2 * $(delta_probe_planned_s) + SMOKE_S + 2 * GAP_S + AFTER_BURN_ALLOW_S + $(delta_burn_planned_s) ))"; then
      log "not enough wall time left for TP=$tp: not started"; DELTA_FAILED="$DELTA_FAILED tp${tp}_not_started_time"; continue
    fi
    gl=$(delta_gpu_list_for "$tp") || die "no GPU list for TP=$tp"
    ENGINE_LABEL="delta-b0-tp$tp"
    DELTA_AFTER_START_S=$(( 2 * $(delta_probe_planned_s) + SMOKE_S + 2 * GAP_S + AFTER_BURN_ALLOW_S + $(delta_burn_planned_s) ))
    delta_engine_up "$tp" "$gl" "$JOB_DIR/tp$tp" || { log "TP=$tp not started (wall time)"; continue; }
    delta_idle_flush
    delta_step "tp${tp}_probe_before" delta_probe "tp$tp" before
    flush_cache || true
    local rc=0 smoke_out="$JOB_DIR/tp$tp/smoke_stdout.txt"
    # what the generator prints goes to a file first (run_gen must run in this shell: it counts the runs), then to the job log
    run_gen configs/agentload_c_closed.yaml "delta_b0_tp${tp}_smoke" --seed 0 --set "arrivals.closed_n=$POP" --set "run.duration_s=$SMOKE_S" > "$smoke_out" 2>&1 || rc=$?
    cat "$smoke_out"
    delta_smoke_summary "tp$tp" "$smoke_out" "$JOB_DIR/tp$tp/smoke_summary.txt"
    if [ "$rc" -eq 0 ]; then DELTA_DONE="$DELTA_DONE tp${tp}_smoke"; else DELTA_FAILED="$DELTA_FAILED tp${tp}_smoke(rc=$rc)"; FAILED_RUNS=$((FAILED_RUNS + 1)); fi
    sleep "$GAP_S"
    delta_idle_flush
    delta_step "tp${tp}_probe_after" delta_probe "tp$tp" after
    flush_cache || true
    delta_engine_down || die "a GPU is still held after stopping the TP=$tp engine"
  done
}

mode_b0_cost() {
  local tp="$COST_TP" gl pool
  gl=$(delta_gpu_list_for "$tp") || die "no GPU list for TP=$tp"
  ENGINE_LABEL="delta-b0-cost-tp$tp"
  DELTA_AFTER_START_S=$(( 2 * $(delta_probe_planned_s) + COST_MIN_S + 2 * GAP_S + AFTER_BURN_ALLOW_S + $(delta_burn_planned_s) ))
  delta_engine_up "$tp" "$gl" "$JOB_DIR" || { log "the engine was not started (wall time): no sweep"; return 0; }
  pool=$(engine_pool_tokens)
  delta_idle_flush
  delta_step "tp${tp}_probe_before" delta_probe "tp$tp" before
  flush_cache || true
  # The sweep gets what is left after the engine is up, less what must follow it (idle, probe, end burn, margin); never more than
  # COST_BUDGET_S. COST_ARGS may carry its own --max-seconds only to make it SHORTER (argparse takes the last one).
  local rem sweep_s="$COST_BUDGET_S" post
  rem=$(remaining_seconds)
  post=$(( IDLE_S + $(delta_probe_planned_s) + AFTER_BURN_ALLOW_S + $(delta_burn_planned_s) + TIME_MARGIN_S ))
  if [ -n "$rem" ] && [ $((rem - post)) -lt "$sweep_s" ]; then sweep_s=$((rem - post)); fi
  echo "$(date +%T) cost sweep budget ${sweep_s}s (COST_BUDGET_S=$COST_BUDGET_S, wall time left ${rem:-unknown}s, reserved after ${post}s)" >> "$JOB_DIR/job_events.log"
  if [ "$sweep_s" -lt 30 ]; then
    log "cost sweep skipped: ${sweep_s}s of budget left"; DELTA_FAILED="$DELTA_FAILED cost_sweep_not_run_time"
  else
    # shellcheck disable=SC2086
    delta_step cost_sweep "$DELTA_TOOL_PY" "$DELTA_TOOLS/cost_sweep.py" --base-url "$BASE_URL" --model "$SERVED_MODEL" \
        --out-dir "$JOB_DIR/cost" --server-log "$SERVER_LOG" --pool-tokens "${pool:-0}" --max-context "$CONTEXT_LEN" \
        --max-seconds "$sweep_s" $COST_ARGS
  fi
  delta_idle_flush
  delta_step "tp${tp}_probe_after" delta_probe "tp$tp" after
  flush_cache || true
  delta_engine_down || die "a GPU is still held after stopping the engine"
}

mode_c0() {   # the warm phase: the same burn code, a long duration; the start and end checks are Part G of the common flow
  local one warm; one=$(delta_burn_planned_s)
  warm=$((C0_TOTAL_S - 2 * (BURN_WARMUP_S + BURN_DURATION_S)))
  [ "$warm" -ge 60 ] || die "C0_TOTAL_S=$C0_TOTAL_S leaves less than 60 s for the warm phase"
  delta_step partG_warm delta_burn warm "$warm" 0
}

# ================================================================================================ time budget
delta_time_left_for() {   # delta_time_left_for SECONDS: true if that much (plus the margin) is left; true if unknown
  local rem; rem=$(remaining_seconds)
  [ -n "$rem" ] || return 0
  [ $(( $1 + TIME_MARGIN_S )) -le "$rem" ]
}
delta_planned_s() {
  local b p n; b=$(delta_burn_planned_s); p=$(delta_probe_planned_s)
  case "$MODE" in
    b0_env) echo $((2 * b + 300)) ;;
    b0_tp) n=$(echo "$TP_LIST" | wc -w | tr -d ' '); echo $((2 * b + n * (STARTUP_ALLOW_S + 2 * p + SMOKE_S + 2 * GAP_S + AFTER_BURN_ALLOW_S))) ;;
    b0_cost) echo $((2 * b + STARTUP_ALLOW_S + 2 * p + COST_MIN_S + 2 * GAP_S + AFTER_BURN_ALLOW_S)) ;;
    c0) echo $((C0_TOTAL_S + 2 * 60)) ;;
    runlist) echo "${DELTA_RL_PLANNED_S:-0}" ;;   # the list's own figure (runlist.py plan): its margin_s is inside it
  esac
}
delta_time_budget() {
  local need rem m="$TIME_MARGIN_S"; [ "$MODE" = "runlist" ] && m=0   # a list's planned seconds already hold its margin_s
  need=$(( $(delta_planned_s) + m )); rem=$(remaining_seconds)
  if [ -z "$rem" ]; then log "time budget: the remaining wall time is unknown; the job path never skips this check"; die "remaining wall time unknown (no squeue answer)"; fi
  log "time budget: need ${need}s (mode $MODE incl. margin ${TIME_MARGIN_S}s), remaining ${rem}s"
  [ "$need" -le "$rem" ] || die "the planned work does not fit the remaining wall time ($need s > $rem s); request a longer --time or reduce TP_LIST, SMOKE_S, COST_BUDGET_S"
}

# ================================================================================================ banner
delta_cpu_model() {
  local m; m=$(lscpu 2>/dev/null | sed -n 's/^Model name:[[:space:]]*//p' | head -1)
  [ -n "$m" ] || m=$(sed -n 's/^model name[[:space:]]*:[[:space:]]*//p' /proc/cpuinfo 2>/dev/null | head -1)
  echo "${m:-unknown}"
}
# What the job ran. Delta's copy of the repository has no .git (it is deployed as a plain copy with a file COMMIT at its top: the first
# line names the commit it was cut from), so git is asked first and the file second; "unknown" only when neither answers.
delta_commit_text() {
  local c first
  c=$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null) || c=""
  if [ -n "$c" ]; then echo "$c"; return 0; fi
  if [ -f "$REPO_DIR/COMMIT" ]; then
    first=$(tr -d '\r' < "$REPO_DIR/COMMIT" | grep -m1 -v '^[[:space:]]*$')
    if [ -n "$first" ]; then echo "$first   [from the file COMMIT at the top of the repository copy; git cannot answer]"; return 0; fi
  fi
  echo unknown
}
delta_sha256_16() {   # the first 16 hex digits of the sha256 of a file, "unavailable" if no tool or no file
  local h=""
  [ -f "$1" ] || { echo unavailable; return 0; }
  if command -v sha256sum >/dev/null 2>&1; then h=$(sha256sum "$1" 2>/dev/null | cut -d' ' -f1)
  elif command -v shasum >/dev/null 2>&1; then h=$(shasum -a 256 "$1" 2>/dev/null | cut -d' ' -f1)
  elif command -v openssl >/dev/null 2>&1; then h=$(openssl dgst -sha256 -r "$1" 2>/dev/null | cut -d' ' -f1); fi
  [ -n "$h" ] && echo "${h:0:16}" || echo unavailable
}
delta_script_hashes() {   # the three scripts of a job, so that a job's log says which scripts it ran
  local f out=""
  for f in slurm/delta_job.sbatch slurm/delta_common.sh slurm/engine_sglang_tp.sh; do out="$out $(basename "$f")=$(delta_sha256_16 "$REPO_DIR/$f")"; done
  echo "${out# }"
}
delta_banner() {
  echo "================ DELTA JOB BANNER ================"
  echo "date:      $(date -Is 2>/dev/null || date)"
  echo "host:      $(hostname)"
  echo "job:       ${SLURM_JOB_ID:-none} name=${SLURM_JOB_NAME:-none} account=${SLURM_JOB_ACCOUNT:-none} partition=${SLURM_JOB_PARTITION:-none} nodelist=${SLURM_JOB_NODELIST:-none}"
  echo "time limit: ${DELTA_TIME_LIMIT:-none}   DELTA_ACCOUNT=${DELTA_ACCOUNT:-none}   DELTA_PARTITION=$DELTA_PARTITION   GPUs on node (slurm): ${SLURM_GPUS_ON_NODE:-unknown}"
  echo "restart count: ${SLURM_RESTART_COUNT:-0} (SLURM_RESTART_COUNT; above 0 means the job was preempted or requeued and started again from its beginning)   DELTA_ALLOW_PREEMPT=${DELTA_ALLOW_PREEMPT:-0}"
  echo "SBATCH_* input env: $(env | grep '^SBATCH_' | tr '\n' ' ' || true)"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-unset}"
  echo "cpu model: $(delta_cpu_model)"
  echo "--- GPU inventory (index, name, bus id, serial, uuid, memory, driver; as the driver offers them)"
  cat "$JOB_DIR/gpu_inventory.csv" 2>/dev/null || echo "(no inventory)"
  echo "--- hardware check"
  cat "$JOB_DIR/hardware_check.txt" 2>/dev/null || echo "(not run)"
  echo "--- nvidia-smi"
  if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi; else echo "nvidia-smi: not found"; fi
  echo "--- nvidia-smi topo -m"
  if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi topo -m; else echo "n/a"; fi
  echo "--- git"
  echo "commit:    $(delta_commit_text)"
  echo "scripts:   sha256 first 16 hex digits: $(delta_script_hashes)"
  echo "branch:    $(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
  if git -C "$REPO_DIR" rev-parse --git-dir >/dev/null 2>&1; then
    echo "dirty:     $(git -C "$REPO_DIR" status --porcelain 2>/dev/null | wc -l | tr -d ' ') changed/untracked paths"
  else
    echo "dirty:     unknown (no git here)"
  fi
  echo "--- parameters"
  if [ "$MODE" = "runlist" ]; then
    # the engine settings, pool, context length, model, sampler interval and burn numbers are the LIST's: they are read after the banner
    # and logged (runlist_settings.txt); the defaults of this script's other modes would only mislead here
    echo "MODE=$MODE ENGINE=$DELTA_ENGINE$([ "$DELTA_ENGINE" = mock ] && echo ' (MOCK ENGINE: a test run, not Delta)')"
    echo "RUNLIST=${RUNLIST:-unset} RUNLIST_JOB=${RUNLIST_JOB:-unset} RUNLIST_SHA256=${RUNLIST_SHA256:-unset} TREE_SHA256=${TREE_SHA256:-unset}"
    echo "engine settings, model, pool, context length, sampler interval and burn numbers: from the list's header (runlist_settings.txt)"
    echo "HEALTH_TIMEOUT_S=$HEALTH_TIMEOUT_S STARTUP_ALLOW_S=$STARTUP_ALLOW_S IDLE_S=$IDLE_S"
  else
  echo "MODE=$MODE ENGINE=$DELTA_ENGINE$([ "$DELTA_ENGINE" = mock ] && echo ' (MOCK ENGINE: a test run, not Delta)') MODEL=$MODEL HF_REVISION=${HF_REVISION:-unpinned}"
  echo "TP_LIST=\"$TP_LIST\" COST_TP=$COST_TP DELTA_GPU_LIST=\"$DELTA_GPU_LIST\" KV_TOKENS=$KV_TOKENS MEM_FRACTION=\"$MEM_FRACTION\" CONTEXT_LEN=$CONTEXT_LEN ENGINE_EXTRA_ARGS=\"$ENGINE_EXTRA_ARGS\""
  echo "HEALTH_TIMEOUT_S=$HEALTH_TIMEOUT_S STARTUP_ALLOW_S=$STARTUP_ALLOW_S SMOKE_S=$SMOKE_S POP=$POP GAP_S=$GAP_S"
  echo "BURN_SIZE=$BURN_SIZE BURN_WARMUP_S=$BURN_WARMUP_S BURN_DURATION_S=$BURN_DURATION_S BURN_ALONE=$BURN_ALONE C0_TOTAL_S=$C0_TOTAL_S"
  echo "PROBE_N=$PROBE_N PROBE_TOKENS=$PROBE_TOKENS SAMPLE_S=$SAMPLE_S COST_BUDGET_S=$COST_BUDGET_S COST_ARGS=\"$COST_ARGS\""
  fi
  echo "DELTA_ROOT=$DELTA_ROOT DELTA_WORK=$DELTA_WORK ENV_SGLANG=$ENV_SGLANG ENV_GEN=$ENV_GEN HF_HOME=$HF_HOME RESULTS_ROOT=$RESULTS_ROOT"
  echo "DELTA_MODULES=\"$DELTA_MODULES\" HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
  echo "--- modules and include variables (the job clears the include variables before any engine start)"
  echo "module list: $(if command -v module >/dev/null 2>&1; then module list 2>&1 | tr '\n' ' '; else echo 'no module command'; fi)"
  echo "include variables before the job cleared them: ${DELTA_INCLUDE_ENV_BEFORE:-not read}"
  echo "include variables now: CPATH=${CPATH:-<unset>} C_INCLUDE_PATH=${C_INCLUDE_PATH:-<unset>} CPLUS_INCLUDE_PATH=${CPLUS_INCLUDE_PATH:-<unset>}"
  echo "CUDA_HOME(shim)=$DELTA_CUDA_SHIM   cc resolves to: $(command -v cc || echo none)   CC=${CC:-unset} CXX=${CXX:-unset}"
  echo "--- environment (SLURM_, CUDA_, NCCL_, HF_, XDG_)"
  env | grep -E '^(SLURM_|CUDA_|NCCL_|HF_|XDG_)' | sort
  echo "=================================================="
}

# ================================================================================================ the driver
delta_quick_kill() {   # kill the engine, its children and the sampler at once, no waits
  echo "$(date +%T) quick kill: engine, its children and the sampler" >> "${JOB_DIR:-/dev/null}/job_events.log" 2>/dev/null
  local p kids=""
  [ -n "${SERVER_PID:-}" ] && kids=$(delta_pids_below "$SERVER_PID")
  local bg=""; if declare -F delta_rl_bg_pids >/dev/null; then bg=$(delta_rl_bg_pids); fi   # MODE=runlist: the load generator, an after-run step, a watcher
  for p in $kids ${SERVER_PID:-} ${GPU_MON_PID:-} ${DELTA_SAMPLER_PID:-} $bg; do kill -9 "$p" 2>/dev/null || true; done
}
delta_on_exit() {
  local rc=$?
  trap - EXIT
  # A step whose output goes to a file (the smoke run's) has fds 1 and 2 redirected while it runs, and a trap that fires then would
  # write the closing line into that file: put the job's own stdout and stderr back first (saved as fds 6 and 7 in delta_main).
  if { true >&6; } 2>/dev/null && { true >&7; } 2>/dev/null; then exec >&6 2>&7; fi
  if [ "$rc" -eq 143 ]; then
    # SIGTERM (the time limit, or scancel): SIGKILL follows after the site's KillWait, so the closing line comes FIRST and
    # nothing here waits; no end check, no orderly engine stop (the node is returned to Slurm in a moment).
    delta_closing "$rc"
    if declare -F delta_rl_on_exit_active >/dev/null; then delta_rl_on_exit_active "SIGTERM (time limit, preemption or scancel)"; fi   # the run under way gets the marker cut
    delta_quick_kill
    exit "$rc"
  fi
  if declare -F delta_rl_on_exit_active >/dev/null; then delta_rl_on_exit_active "the job ended with exit status $rc"; fi
  # after a failure the cause is in the engine log: put its last lines into the job's own log; MODE=runlist does not once a load has run on
  # that engine (DELTA_TAIL_BLOCKED): the engine's log of a loaded engine carries the load's own numbers (hit rates, queue lengths)
  if [ "$rc" -ne 0 ] && [ "${DELTA_TAIL_BLOCKED:-0}" != "1" ]; then
    local sl="${SERVER_LOG:-}"   # the log of the engine start that was under way
    if [ -n "$sl" ] && [ -s "$sl" ]; then echo "---- last 60 lines of $sl ----"; tail -n 60 "$sl"; echo "---- end of $sl ----"; fi
  fi
  delta_engine_down >/dev/null 2>&1 || true
  if [ "$DELTA_END_PENDING" = "1" ] && [ "$rc" -ne 143 ]; then delta_end_burn; fi
  delta_sampler_stop
  delta_closing "$rc"
  exit "$rc"
}

delta_validate() {
  local t n
  case "$MODE" in b0_env|b0_tp|b0_cost|c0|runlist) ;; *) die "MODE must be b0_env|b0_tp|b0_cost|c0|runlist, got '$MODE'" ;; esac
  case "$OUTPUT_FEEDBACK" in server|synthetic) ;; *) die "OUTPUT_FEEDBACK must be server|synthetic, got '$OUTPUT_FEEDBACK'" ;; esac
  n=$(echo "$DELTA_GPU_IDS" | tr ',' '\n' | grep -c .)
  if [ "$MODE" = "b0_tp" ]; then
    [ -n "$TP_LIST" ] || die "TP_LIST is empty"
    for t in $TP_LIST; do case "$t" in 1|2|4) ;; *) die "TP_LIST entries must be 1, 2 or 4, got '$t'" ;; esac; [ "$t" -le "$n" ] || die "TP=$t needs $t GPUs, the node has $n"; done
  fi
  if [ "$MODE" = "b0_cost" ]; then case "$COST_TP" in 1|2|4) ;; *) die "COST_TP must be 1, 2 or 4, got '$COST_TP'" ;; esac; [ "$COST_TP" -le "$n" ] || die "COST_TP=$COST_TP needs $COST_TP GPUs, the node has $n"; fi
  case "$MODE" in b0_tp|b0_cost|runlist) local v; for v in $(engine_required_vars); do require_set "$v"; done ;; esac
  if [ "$MODE" = "runlist" ]; then delta_rl_validate_vars; fi
  return 0
}

# Job 23997464 showed the second cause of the same error: the kernel build runs "nvcc -ccbin cc", and on Delta the first "cc" on the
# PATH is the Cray compiler wrapper (craype), which adds the CUDA 13.2 include directories itself whatever CPATH says. The job takes
# the craype directories out of the PATH, so "cc" is the system gcc, and names gcc and g++ in CC and CXX (the login shell sets cc, CC).
delta_plain_compiler_env() {
  PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '/cray/pe/craype' | paste -sd: -)
  export PATH CC=gcc CXX=g++
}

delta_check_shim() {   # the files the engine's kernel build needs; a set-up step of the note, not something a job builds
  local rc=0 f
  : > "$JOB_DIR/shim_check.txt"
  for f in bin/nvcc lib64/libcudart.so lib64/stubs/libcuda.so; do
    if [ -e "$DELTA_CUDA_SHIM/$f" ]; then echo "ok:      $DELTA_CUDA_SHIM/$f" >> "$JOB_DIR/shim_check.txt"
    else echo "MISSING: $DELTA_CUDA_SHIM/$f" >> "$JOB_DIR/shim_check.txt"; rc=1; fi
  done
  [ "${ATTN_BACKEND:-flashinfer}" = "triton" ] && return 0
  return "$rc"
}

delta_main() {
  cd "$REPO_DIR" || die "cannot cd to $REPO_DIR"
  if [ -n "$DELTA_MODULES" ] && command -v module >/dev/null 2>&1; then module load $DELTA_MODULES || die "module load $DELTA_MODULES failed"; fi
  # The default cudatoolkit module of the login shell sets CPATH to its CUDA 13.2 headers, which outrank the shim's 13.0 headers that
  # FlashInfer passes as -isystem ("CUDA compiler and CUDA toolkit headers are incompatible"): clear them before anything starts.
  DELTA_INCLUDE_ENV_BEFORE="CPATH=${CPATH:-<unset>} C_INCLUDE_PATH=${C_INCLUDE_PATH:-<unset>} CPLUS_INCLUDE_PATH=${CPLUS_INCLUDE_PATH:-<unset>}"
  unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH
  delta_plain_compiler_env
  require_set ENV_GEN
  if [ -z "${PORT:-}" ]; then PORT=$((20000 + ${SLURM_JOB_ID:-$$} % 20000)); local tries=0
    while port_in_use "$PORT" && [ "$tries" -lt 50 ]; do PORT=$((PORT + 1)); tries=$((tries + 1)); done; fi
  # The probe and the sweep use the default paths /v1/completions and /flush_cache (also the engine files' FLUSH_PATH); they are
  # not passed on the command line because Git Bash rewrites an argument that starts with a slash.
  [ "${FLUSH_PATH:-/flush_cache}" = "/flush_cache" ] || die "FLUSH_PATH is ${FLUSH_PATH:-}, the sweep tool's default is /flush_cache"
  : "${REQUEST_TOKEN_IDS:=$([ "$OUTPUT_FEEDBACK" = "server" ] && echo true || echo false)}"
  export REQUEST_TOKEN_IDS
  BASE_URL="http://127.0.0.1:$PORT"
  TS=$(date +%Y%m%d-%H%M%S)
  JOB_DIR="$RESULTS_ROOT/delta_job_logs/${SLURM_JOB_ID:-local}-$TS"
  mkdir -p "$JOB_DIR" "$REPO_DIR/logs"
  STAGE_DIR="$JOB_DIR"; SERVER_LOG="$JOB_DIR/server.log"
  : "${SERVED_MODEL:=$MODEL}"
  DELTA_GPU_IDS=""
  exec 6>&1 7>&2     # the job's own stdout and stderr, for delta_on_exit
  trap 'delta_on_exit' EXIT
  trap 'exit 143' TERM INT
  local py
  for py in "$DELTA_TOOL_PY" "$DELTA_BURN_PY"; do
    [ -x "$py" ] || die "the helper python '$py' is not an executable file (DELTA_ENV_GEN=$DELTA_ENV_GEN, DELTA_ENV_ENGINE=$DELTA_ENV_ENGINE; set DELTA_ENV_GEN, DELTA_TOOL_PY or DELTA_BURN_PY)"
  done
  # the CUDA shim is a set-up step (bash slurm/make_cuda_shim.sh <engine env> <shim dir>): looked for before any node time is spent
  [ "$DELTA_ENGINE" = "sglang" ] && case "$MODE" in b0_env|b0_tp|b0_cost|runlist) delta_check_shim || die "the CUDA shim '$DELTA_CUDA_SHIM' is missing or incomplete (see $JOB_DIR/shim_check.txt; build it with: bash slurm/make_cuda_shim.sh $DELTA_ENV_ENGINE $DELTA_CUDA_SHIM)" ;; esac
  local inv_rc=0
  delta_inventory || inv_rc=$?
  HW="$(hardware_string)"; export AGENTLOAD_HARDWARE="$HW"
  delta_banner 2>&1 | tee "$JOB_DIR/banner.txt"
  [ "$inv_rc" -eq 0 ] || die "hardware check failed: $(tr '\n' ' ' < "$JOB_DIR/hardware_check.txt" 2>/dev/null | cut -c1-400)"
  delta_validate
  if [ "$MODE" = "runlist" ]; then
    delta_rl_prepare_list   # the list and the settings from its header (MODEL, HF_REVISION, ...): BEFORE record_environment, which lists the snapshots of MODEL
    record_environment      # also with the mock engine: the job check compares these files' hashes with the list's
    delta_rl_prepare        # the time budget, the tree check, the job check, the flag check, the job check again (a refusal exits 2)
  else
    [ "$DELTA_ENGINE" = "mock" ] || record_environment
    delta_time_budget
  fi
  case "$MODE" in b0_tp|b0_cost) check_flags_or_die ;; esac    # before any node time is spent on a burn
  delta_step sampler delta_sampler_start || true
  # a run-list job has no Part G at its end: the last run's after-run check has done it (specification Sec. 3 step 5)
  [ "$MODE" = "runlist" ] || DELTA_END_PENDING=1
  delta_step partG_start delta_burn start || true
  if [ "$MODE" = "runlist" ]; then delta_rl_start_gate; fi   # a start gate in the list's header refuses a slow node before any run (exit 2)
  case "$MODE" in
    b0_env) mode_b0_env ;;
    b0_tp) mode_b0_tp ;;
    b0_cost) mode_b0_cost ;;
    c0) mode_c0 ;;
    runlist) mode_runlist ;;
  esac
  delta_end_burn
  log "mode $MODE finished (failed steps: ${DELTA_FAILED:-none}); job dir $JOB_DIR"
  [ -z "$DELTA_FAILED" ] && [ "$FAILED_RUNS" -eq 0 ]
}

check_flags_or_die() {   # before any engine start: the flags the launch command uses must be in the installed --help
  local rc=0
  check_engine_flags > "$JOB_DIR/flag_check.txt" 2>&1 || rc=$?
  cat "$JOB_DIR/flag_check.txt"
  [ "$rc" -eq 0 ] || die "engine flag/env-var check failed; the installed --help text is saved in $JOB_DIR/engine_help.txt (see $JOB_DIR/flag_check.txt)"
  DELTA_DONE="$DELTA_DONE engine_flags"
}

# MODE=runlist: the job of one run list (functions only; they are called from delta_main above)
source "$REPO_DIR/slurm/delta_runlist.sh"
